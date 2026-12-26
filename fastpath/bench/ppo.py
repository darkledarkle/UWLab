"""Measure stock rsl_rl.PPO.update on one real rollout. Every repeat restores the same batch, weights and RNG."""
import copy
import json
import random
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from common import STATE, gpu_state, parser, sync, task_env
from steps import Split, distribution


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    return copy.deepcopy(value)


def make_algorithm(env, args):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.algorithms import PPO
    agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point").to_dict()
    registered = agent["algorithm"]["class_name"]
    agent["algorithm"]["class_name"] = "PPO"
    # The requested stock PPO has no auxiliary latent-return loss. Keep both registered models.
    agent["algorithm"].pop("return_head_coef", None)
    if args.num_mini_batches:
        agent["algorithm"]["num_mini_batches"] = args.num_mini_batches
    agent["multi_gpu"] = None
    agent["device"] = args.device
    agent["seed"] = args.seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.get("clip_actions"))
    algorithm = PPO.construct_algorithm(wrapper.get_observations(), wrapper, copy.deepcopy(agent), args.device)
    return wrapper, algorithm, agent, registered


def collect(wrapper, alg, cfg, pointcloud_inputs=None):
    obs = wrapper.get_observations()
    alg.train_mode()
    with torch.inference_mode():
        for _ in range(cfg["num_steps_per_env"]):
            if pointcloud_inputs is not None:
                pointcloud_inputs.capture()
            action = alg.act(obs)
            obs, rewards, dones, extras = wrapper.step(action)
            alg.process_env_step(obs, rewards, dones, extras)
        alg.compute_returns(obs)


STORAGE = ("actions", "rewards", "dones", "values", "actions_log_prob", "distribution_params",
           "returns", "advantages")


def precision_settings():
    return dict(matmul=torch.get_float32_matmul_precision(), cudnn_tf32=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic)


def save_replay(path, alg, cfg, initial, rng_cpu, rng_device, args, registered, pointcloud_inputs=None):
    st = alg.storage
    storage = {k: cpu_tree(getattr(st, k)) for k in STORAGE}
    storage["observations"] = {k: cpu_tree(v) for k, v in st.observations.items()
                               if pointcloud_inputs is None or k != "pointcloud"}
    bundle = dict(storage=storage, initial=initial, cfg=cfg, rng_cpu=rng_cpu, rng_device=rng_device,
                  learning_rate=alg.learning_rate, num_envs=st.num_envs, length=st.step,
                  task=args.task, bank=str(args.bank), seed=args.seed, registered_algorithm=registered,
                  precision=precision_settings())
    if pointcloud_inputs is not None:
        from reference.pointcloud_archive import encode
        bundle["pointcloud_archive"] = encode(st.observations["pointcloud"], pointcloud_inputs)
        # Protocol 4 writes compressed byte buffers directly.
        torch.save(bundle, path, pickle_protocol=4)
    else:
        torch.save(bundle, path)


def restore_rollout(alg, bundle, device):
    st = alg.storage
    data = bundle["storage"]
    for k in STORAGE:
        saved = data[k]
        if isinstance(saved, tuple):
            setattr(st, k, tuple(v.to(device) for v in saved))
        else:
            getattr(st, k).copy_(saved)
    for k, value in data["observations"].items():
        st.observations[k].copy_(value)
    st.step = bundle["length"]


def measured_update(alg, device, timed, norms=False):
    timer = Split(device)
    clipped = []
    with ExitStack() as stack:
        if timed:
            timer.wrap(stack, alg.actor, "forward", "actor_forward")
            timer.wrap(stack, alg.critic, "forward", "critic_forward")
            timer.wrap(stack, torch.Tensor, "backward", "backward")
            timer.wrap(stack, alg.optimizer, "step", "optimizer")
            generator = alg.storage.mini_batch_generator

            def batches(*args, **kwargs):
                iterator = generator(*args, **kwargs)
                for _ in range(alg.num_learning_epochs * alg.num_mini_batches):
                    with timer.scope("minibatch_construction"):
                        batch = next(iterator)
                    yield batch
                if next(iterator, None) is not None:
                    raise RuntimeError("Unexpected number of PPO minibatches")

            stack.enter_context(patch.object(alg.storage, "mini_batch_generator", batches))
        if norms:
            clip = torch.nn.utils.clip_grad_norm_

            def capture(*args, **kwargs):
                norm = clip(*args, **kwargs)
                clipped.append(norm.detach())
                return norm
            stack.enter_context(patch.object(torch.nn.utils, "clip_grad_norm_", capture))
        sync(device)
        start = time.perf_counter()
        losses, stats = alg.update()
        sync(device)
        elapsed_ms = (time.perf_counter() - start) * 1000
    values = dict(timer.ms)
    if timed:
        values["forward"] = values["actor_forward"] + values["critic_forward"]
        values["other"] = elapsed_ms - sum(values[k] for k in ("forward", "backward", "minibatch_construction"))
        # optimizer is a separately observed subset of other
    grad_norm = {}
    if norms:
        expected = 2 * alg.num_learning_epochs * alg.num_mini_batches
        if len(clipped) != expected:
            raise ValueError(f"Stock PPO clip calls: expected {expected}, got {len(clipped)}")
        samples = torch.stack(clipped).cpu().tolist()
        grad_norm = dict(actor=samples[::2], critic=samples[1::2])
    return dict(total=elapsed_ms, **values, calls=dict(timer.calls), losses=losses, stats=stats, grad_norm=grad_norm)


def execute(env, args):
    pointcloud_inputs = None
    if args.replay:
        from rsl_rl.algorithms import PPO
        from tensordict import TensorDict
        import warp as wp
        torch.cuda.set_device(args.device)
        wp.init()  # Standalone replay uses the shared Torch/Warp synchronization timer.
        args.out.mkdir(parents=True, exist_ok=True)
        bundle = torch.load(args.replay, map_location="cpu", weights_only=False)
        if "pointcloud_archive" in bundle:
            from reference.pointcloud_archive import decode
            bundle["storage"]["observations"]["pointcloud"] = decode(bundle.pop("pointcloud_archive"))
        cfg = copy.deepcopy(bundle["cfg"])
        registered = bundle.get("registered_algorithm", cfg["algorithm"]["class_name"])
        precision = bundle["precision"]
        torch.set_float32_matmul_precision(precision["matmul"])
        torch.backends.cudnn.allow_tf32 = precision["cudnn_tf32"]
        torch.backends.cudnn.benchmark = precision["cudnn_benchmark"]
        torch.backends.cudnn.deterministic = precision["cudnn_deterministic"]
        if bundle["num_envs"] != args.num_envs or args.task != bundle["task"]:
            raise ValueError("Replay requires the recorded task and env count.")
        num_actions = bundle["storage"]["actions"].shape[-1]
        dims = SimpleNamespace(num_envs=bundle["num_envs"], num_actions=num_actions)
        obs = TensorDict({k:v[0].to(args.device) for k,v in bundle["storage"]["observations"].items()},
                         batch_size=[args.num_envs])
        alg = PPO.construct_algorithm(obs, dims, copy.deepcopy(cfg), args.device)
        restore_rollout(alg, bundle, args.device)
        initial, rng_cpu, rng_device = (bundle[k] for k in ("initial", "rng_cpu", "rng_device"))
    else:
        before = gpu_state(args.device)
        stage = "algorithm construction"
        try:
            wrapper, alg, cfg, registered = make_algorithm(env, args)
            stage = "rollout collection"
            if args.compact_record:
                from reference.pointcloud_archive import ScenePointCloudInputs
                pointcloud_inputs = ScenePointCloudInputs(env.unwrapped)
            collect(wrapper, alg, cfg, pointcloud_inputs)
        except Exception as exc:
            failure = dict(task=args.task, env_count=args.num_envs, gpu=before, seed=args.seed,
                           bank=str(args.bank), stage=stage, error=repr(exc), complete=False,
                           transitions_collected=alg.storage.step if stage == "rollout collection" else 0)
            (args.out / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
            raise
        initial = cpu_tree(alg.save())
        rng_cpu = torch.get_rng_state()
        rng_device = torch.cuda.get_rng_state(args.device)
    count = alg.storage.step
    if count != cfg["num_steps_per_env"] or count != alg.storage.num_transitions_per_env:
        raise ValueError(f"Expected a full {cfg['num_steps_per_env']}-step rollout, got {count}")
    samples = alg.storage.num_envs * count
    observation_bytes = sum(t.nbytes for t in alg.storage.observations.values())
    storage_bytes = observation_bytes
    for name in STORAGE:
        data = getattr(alg.storage, name)
        storage_bytes += sum(t.nbytes for t in data) if isinstance(data, tuple) else data.nbytes
    result = dict(task=args.task, env_count=args.num_envs, gpu=gpu_state(args.device), seed=args.seed,
                  bank=str(args.bank), algorithm="rsl_rl.algorithms.PPO", registered_algorithm=registered,
                  cfg=cfg, transitions_per_env=count, num_minibatches=alg.num_mini_batches,
                  epochs=alg.num_learning_epochs, minibatch_samples=samples // alg.num_mini_batches,
                  storage_bytes=storage_bytes, observation_bytes=observation_bytes, precision=precision_settings(),
                  observation_shapes={k:list(v.shape) for k,v in alg.storage.observations.items()})
    if args.record:
        save_replay(args.out / "ppo.pt", alg, cfg, initial, rng_cpu, rng_device, args, registered, pointcloud_inputs)
        result["pointcloud_archive"] = "scene-pointcloud-xor-v1" if pointcloud_inputs is not None else None
        result["replay_bytes"] = (args.out / "ppo.pt").stat().st_size
    rows = []
    repeat_count = 1 if (args.record or args.replay) else 7
    for i in range(repeat_count):
        alg.load(initial, None, True)
        alg.storage.step = count
        torch.set_rng_state(rng_cpu)
        torch.cuda.set_rng_state(rng_device, args.device)
        before = gpu_state(args.device)
        timed = i > 0 and i % 2 == 0
        row = measured_update(alg, args.device, timed=timed, norms=i == 0)
        row.update(gpu_before=before, gpu_after=gpu_state(args.device))
        rows.append(row)
        print("PPO update", i, f"{row['total']:.3f} ms", flush=True)
    if repeat_count == 1:
        result.update(rows[0])
    else:
        plain, instrumented = rows[1::2], rows[2::2]
        plain_time = distribution([row["total"] for row in plain])
        result.update(warmup=rows[0], plain=plain, plain_ms=plain_time, repeats=instrumented,
                      summary_ms={k: distribution([r[k] for r in instrumented])
                                  for k in ("total", "actor_forward", "critic_forward", "forward", "backward",
                                            "minibatch_construction", "optimizer", "other")})
        result["overhead_vs_plain_pct"] = 100 * (result["summary_ms"]["total"]["mean"] / plain_time["mean"] - 1)
    (args.out / "ppo.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = parser(__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--compact-record", action="store_true", help="Record the state rollout with lossless point-cloud compression.")
    mode.add_argument("--replay", type=Path)
    p.add_argument("--num_mini_batches", type=int)
    args = p.parse_args()
    if args.compact_record:
        if args.task != STATE:
            p.error("--compact-record requires the state task")
        args.record = True
    if args.replay:
        args.replay = args.replay.resolve(strict=True)
        execute(None, args)
    else:
        with task_env(args) as env:
            execute(env, args)
