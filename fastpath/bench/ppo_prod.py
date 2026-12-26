"""Record one production RGB rollout, or replay its production PPO update without a simulator."""
import argparse
import copy
import json
import os
import subprocess
import threading
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from common import RGB, ROOT, gpu_state, parser, sync, task_env
from ppo import STORAGE, cpu_tree, precision_settings
from steps import Split, distribution

OUT = ROOT / "logs/probes/2026-12-25_fastpath_round4_ppo"
CKPT = Path.home() / "research/UWLab-pomdp-lab31/logs/probes/2026-12-25_latent_vs_vision_config/ckpt/model_600.pt"


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def collect(env, args):
    import yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.algorithms import PPO
    from rsl_rl.utils import find_nonfinite, raise_if_nonfinite
    from uwlab_rl.rsl_rl.runner import _restore_curriculum_state

    cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point").to_dict()
    reference = yaml.full_load(CKPT.with_name("agent.yaml").read_text())
    for key in ("actor", "critic", "obs_groups", "algorithm", "num_steps_per_env", "torch_compile_mode"):
        if json.dumps(reference[key], sort_keys=True) != json.dumps(cfg[key], sort_keys=True):
            raise ValueError(f"Registered {key} differs from checkpoint config: {cfg[key]} vs {reference[key]}")
    cfg.update(device=args.device, multi_gpu=None)
    cfg["algorithm"]["num_mini_batches"] = 8
    wrapper = RslRlVecEnvWrapper(env, clip_actions=cfg["clip_actions"])
    alg = PPO.construct_algorithm(wrapper.get_observations(), wrapper, copy.deepcopy(cfg), args.device)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    alg.load(ckpt, None, strict=True)
    if curriculum := (ckpt.get("infos") or {}).get("env_curriculum"):
        _restore_curriculum_state(env.unwrapped, curriculum, str(CKPT))
    limit = wrapper.max_episode_length
    if isinstance(limit, torch.Tensor):
        wrapper.episode_length_buf = (torch.rand_like(wrapper.episode_length_buf, dtype=torch.float)
                                      * limit.to(wrapper.device)).to(wrapper.episode_length_buf.dtype)
    else:
        wrapper.episode_length_buf = torch.randint_like(wrapper.episode_length_buf, high=int(limit))
    obs = wrapper.get_observations().to(args.device)
    alg.train_mode()
    with torch.inference_mode():
        nonfinite = {}
        for _ in range(cfg["num_steps_per_env"]):
            actions = alg.act(obs)
            obs, rewards, dones, extras = wrapper.step(actions.to(wrapper.device))
            if cfg.get("check_for_nan", True):
                for key, flag in find_nonfinite(obs, rewards, dones, extras).items():
                    nonfinite[key] = nonfinite[key] | flag if key in nonfinite else flag
            obs, rewards, dones = (v.to(args.device) for v in (obs, rewards, dones))
            alg.process_env_step(obs, rewards, dones, extras)
        raise_if_nonfinite(nonfinite)
        alg.compute_returns(obs)
    return alg, cfg


def record(env, args):
    alg, cfg = collect(env, args)
    st = alg.storage
    assert st.step == st.num_transitions_per_env == 32 and st.num_envs == 2048
    path = args.batch
    path.mkdir(parents=True, exist_ok=True)
    manifest = dict(cfg=cfg, precision=precision_settings(), task=args.task, checkpoint=str(CKPT),
                    num_envs=st.num_envs, length=st.step, num_actions=st.actions.shape[-1],
                    learning_rate=alg.learning_rate, bank=str(args.bank), gpu=gpu_state(args.device), obs={})
    for key, value in st.observations.items():
        manifest["obs"][key] = dict(shape=list(value.shape), dtype=str(value.dtype).split(".")[-1])
        # One time slice at a time (192 MiB for DINO). Never pickle a view of a larger CPU storage.
        for i, chunk in enumerate(value.unbind(0)):
            torch.save(chunk.detach().cpu(), path / f"{key}-{i:02}.pt")
    torch.save({key: cpu_tree(getattr(st, key)) for key in STORAGE}, path / "transitions.pt")
    initial = dict(initial=cpu_tree(alg.save()), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(args.device))
    torch.save(initial, path / "initial.pt")
    write_json(path / "manifest.json", manifest)
    reset(alg, initial, manifest, None)
    write_json(args.out / "sim.json", measure(alg, args.device, norms=True))


def reset(alg, initial, manifest, seed):
    # load_state_dict may reuse CPU Adam step tensors. Clone before every load.
    alg.load(copy.deepcopy(initial["initial"]), None, strict=True)
    alg.storage.step = manifest["length"]  # clear() only resets step; rollout buffers are read-only during update.
    alg.learning_rate = manifest["learning_rate"]
    torch.set_rng_state(initial["cpu"])
    torch.cuda.set_rng_state(initial["cuda"], alg.device)
    if seed is not None:
        torch.cuda.manual_seed(seed)


def replay(args):
    import warp as wp
    from rsl_rl.algorithms import PPO
    from tensordict import TensorDict

    wp.init()
    path = args.batch
    manifest = json.loads((path / "manifest.json").read_text())
    cfg = copy.deepcopy(manifest["cfg"])
    cfg["device"] = args.device
    if os.environ.get("FASTPATH_PPO_MB"):  # replay-only override, e.g. the registered 4
        cfg["algorithm"]["num_mini_batches"] = int(os.environ["FASTPATH_PPO_MB"])
    precision = manifest["precision"]
    torch.set_float32_matmul_precision(precision["matmul"])
    for key in ("tf32", "benchmark", "deterministic"):
        setattr(torch.backends.cudnn, "allow_tf32" if key == "tf32" else key, precision["cudnn_" + key])
    env = SimpleNamespace(num_envs=manifest["num_envs"], num_actions=manifest["num_actions"])
    obs = TensorDict({k: torch.empty(v["shape"][1:], dtype=getattr(torch, v["dtype"]), device=args.device)
                      for k, v in manifest["obs"].items()}, batch_size=[env.num_envs])
    if args.fast:
        from src.ppo import fast_config
        cfg = fast_config(cfg)
    alg = PPO.construct_algorithm(obs, env, cfg, args.device)
    del obs
    for key, target in alg.storage.observations.items():
        for i in range(manifest["length"]):
            target[i].copy_(torch.load(path / f"{key}-{i:02}.pt", map_location="cpu", weights_only=True))
    for key, value in torch.load(path / "transitions.pt", weights_only=True).items():
        if isinstance(value, tuple):
            setattr(alg.storage, key, tuple(v.to(args.device) for v in value))
        else:
            getattr(alg.storage, key).copy_(value)
    initial = torch.load(path / "initial.pt", map_location="cpu", weights_only=False)
    alg.train_mode()
    reset(alg, initial, manifest, args.permutation_seed)
    return alg, initial, manifest


def measure(alg, device, split=False, norms=False):
    timer = Split(device)
    clipped, lrs = [], []
    with ExitStack() as stack:
        if norms:
            clip = torch.nn.utils.clip_grad_norm_
            def capture(*args, **kwargs):
                norm = clip(*args, **kwargs)
                clipped.append(norm.detach())
                return norm
            stack.enter_context(patch.object(torch.nn.utils, "clip_grad_norm_", capture))
            stack.enter_context(alg.optimizer.register_step_pre_hook(
                lambda opt, a, k: lrs.append(opt.param_groups[0]["lr"])))
        if split:
            for obj, method, label in (
                (alg.actor, "forward", "actor"), (alg.critic, "forward", "critic"),
                (alg._raw_actor, "predict_return", "return_head"), (torch.Tensor, "backward", "backward"),
                (alg.optimizer, "step", "optimizer"), (alg.actor, "update_normalization", "normalization"),
                (alg.critic, "update_normalization", "normalization")
            ):
                timer.wrap(stack, obj, method, label)
            generator = alg.storage.mini_batch_generator
            def batches(*args, **kwargs):
                iterator = generator(*args, **kwargs)
                for _ in range(alg.num_learning_epochs * alg.num_mini_batches):
                    with timer.scope("gather"):
                        batch = next(iterator)
                    yield batch
                assert next(iterator, None) is None
            stack.enter_context(patch.object(alg.storage, "mini_batch_generator", batches))
        sync(device)
        start = time.perf_counter()
        losses, stats = alg.update()
        sync(device)
        total = 1000 * (time.perf_counter() - start)
    values = dict(timer.ms)
    if split:
        values["other"] = total - sum(values.values())
        values["forward"] = sum(values[k] for k in ("actor", "critic", "return_head"))
    result = dict(ms=dict(total=total, **values), calls=dict(timer.calls), losses=losses, stats=stats)
    if norms:
        n = alg.num_learning_epochs * alg.num_mini_batches
        assert len(clipped) == 2 * n and len(lrs) == n
        norms_cpu = torch.stack(clipped).cpu().tolist()
        result.update(actor=norms_cpu[::2], critic=norms_cpu[1::2], lr=lrs)
    return result


@contextmanager
def occupancy_guard(args):
    # gpu-claim releases its startup lock once it sees a CUDA context. A second
    # real job can occasionally enter before the first has allocated 1 GiB.
    # Passively record occupancy without altering the queue or other processes.
    samples = []
    stopped = threading.Event()
    occupied = threading.Event()
    def occupancy():
        sample = dict(time=time.time(), others=[], status=0)
        try:
            result = subprocess.run(["nvidia-smi", "-i", str(torch.device(args.device).index),
                                     "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, check=True, timeout=5)
            for line in result.stdout.splitlines():
                pid, mib = (s.strip() for s in line.split(","))
                if int(pid) != os.getpid():
                    sample["others"].append(dict(pid=int(pid), mib=int(mib)))
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            sample.update(status=getattr(exc, "returncode", 1), error=str(exc))
        samples.append(sample)
        if sample["status"] or any(p["mib"] >= 1024 for p in sample["others"]):
            occupied.set()

    def check_occupancy():
        if occupied.is_set():
            write_json(args.out / "occupancy.json", samples)
            print("Timing stopped: GPU occupancy check failed; see occupancy.json", flush=True)
            raise SystemExit(76)

    def monitor():
        while not stopped.wait(1):
            occupancy()

    occupancy()
    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    try:
        check_occupancy()
        yield samples, check_occupancy
    finally:
        stopped.set()
        worker.join()
        occupancy()
        check_occupancy()


def timings(alg, initial, manifest, args):
    rows = []
    with occupancy_guard(args) as (samples, check_occupancy):
        for i in range(7):
            check_occupancy()
            reset(alg, initial, manifest, args.permutation_seed)
            row = measure(alg, args.device, split=i in (2, 4, 6))
            row["gpu"] = gpu_state(args.device)
            rows.append(row)

    def summary(group):
        return {k: distribution([r["ms"][k] for r in group]) for k in group[0]["ms"]}
    uncontended = all(s["status"] == 0 and all(p["mib"] is not None and p["mib"] < 1024 for p in s["others"])
                      for s in samples)
    return dict(warmup=rows[0], rows=rows[1:], plain=summary(rows[1::2]), split=summary(rows[2::2]),
                pid=os.getpid(), occupancy=samples, uncontended=uncontended)


def main():
    if "--record" in sys.argv:
        p = parser(__doc__)
        p.add_argument("--record", action="store_true")
        p.set_defaults(task=RGB)
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--device", required=True)
        p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=Path, default=OUT / "batch")
    p.add_argument("--mode", choices=("verify", "timing", "gate", "profile"), default="verify")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--permutation-seed", type=int)
    p.add_argument("--uuid")
    args = p.parse_args()
    args.out = args.out.resolve()
    args.batch = args.batch.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    before = gpu_state(args.device)
    if args.uuid and before["uuid"] != args.uuid:
        print(f"Claimed {before['uuid']}; require {args.uuid}.", flush=True)
        sys.exit(75)
    torch.cuda.set_device(args.device)
    if getattr(args, "record", False):
        # train.py sets these before gym.make. The task's Newton constructor can override them.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = False
        with task_env(args) as env:
            record(env, args)
        return
    alg, initial, manifest = replay(args)
    if args.mode == "timing":
        result = timings(alg, initial, manifest, args)
    elif args.mode == "gate":
        from ppo_evidence import gate_sample
        result = gate_sample(alg, args, initial, manifest)
    elif args.mode == "profile":
        from ppo_profile import profile
        result = profile(alg, args, initial, manifest)
    else:
        result = measure(alg, args.device, norms=True)
    result.update(gpu_before=before, gpu_after=gpu_state(args.device), precision=precision_settings())
    write_json(args.out / "result.json", result)
    print(args.out / "result.json", flush=True)


if __name__ == "__main__":
    main()
