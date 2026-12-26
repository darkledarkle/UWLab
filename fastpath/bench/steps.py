"""Warmed policy-step wall times on the unmodified registered env. Times exclusive and nested calls."""
import functools
import hashlib
import json
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

import torch
from common import RGB, gpu_state, parser, sync, task_env


def distribution(values):
    return dict(mean=mean(values), std=stdev(values) if len(values) > 1 else 0,
                min=min(values), max=max(values))


class Split:
    """Time completed CUDA/Warp work, subtract all nested instrumented call durations."""
    def __init__(self, device):
        self.device = device
        self.ms = Counter()
        self.calls = Counter()
        self.children = []

    @contextmanager
    def scope(self, label):
        sync(self.device)
        start = time.perf_counter()
        self.children.append(0.0)
        try:
            yield
        finally:
            sync(self.device)
            elapsed = (time.perf_counter() - start) * 1000
            nested = self.children.pop()
            self.ms[label] += elapsed - nested
            self.calls[label] += 1
            if self.children:
                self.children[-1] += elapsed

    def wrap(self, stack, obj, method, label):
        original = getattr(obj, method)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            with self.scope(label):
                return original(*args, **kwargs)
        stack.enter_context(patch.object(obj, method, wrapped))


def hook_steps(stack, u, timer):
    timer.wrap(stack, u.sim, "step", "physics")
    timer.wrap(stack, u, "_reset_idx", "reset")
    timer.wrap(stack, u.sim, "forward", "reset")
    timer.wrap(stack, u.observation_manager, "compute", "observations")
    if "dino" in u.observation_manager._group_obs_term_cfgs:
        from isaaclab.sensors.camera import Camera
        dino = u.observation_manager._group_obs_term_cfgs["dino"][0].func
        timer.wrap(stack, dino, "_features", "dino")
        timer.wrap(stack, Camera, "_prepare_camera", "camera_render")
        timer.wrap(stack, type(u.sim.render_context), "render_into_cameras", "camera_render")


def actor_from_checkpoint(task, path, obs, action_dim, device):
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.utils import resolve_class
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point").to_dict()
    model, cfg = resolve_class(agent["actor"])
    actor = model(obs, agent["obs_groups"], "actor", action_dim, **cfg).to(device).eval()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    return actor, dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       iteration=ckpt["iter"], model=type(actor).__name__, strict_actor_load=True)


@torch.inference_mode()
def run(env, args, hooks=None):
    from tensordict import TensorDict
    u = env.unwrapped
    A = u.action_manager.total_action_dim
    count = args.warmup + 2 * args.repeats * args.steps
    sequences = torch.rand(count, u.num_envs, A, generator=torch.Generator().manual_seed(123))
    sequences = (sequences * 2 - 1).to(u.device)
    renderer = None
    labels = ["physics", "camera_render", "dino", "observations", "reset", "policy_inference", "other"]
    for policy in ["random"] + (["trained"] if args.checkpoint else []):
        # Restore the per-arm reset/phase/action seeds before the warm-up.
        torch.manual_seed(args.seed)
        obs, _ = env.reset(seed=args.seed)
        if args.renderer == "fast" and renderer is None:
            from src.render import fast_renderer
            renderer = hooks.enter_context(fast_renderer(u))
        u.episode_length_buf[:] = torch.randint_like(u.episode_length_buf, high=int(u.max_episode_length))
        actor, checkpoint = None, None
        if policy == "trained":
            actor, checkpoint = actor_from_checkpoint(args.task, args.checkpoint,
                                                      TensorDict(obs, batch_size=[u.num_envs]), A, u.device)
        index = 0

        def block(steps, timer=None):
            nonlocal obs, index
            sync(u.device)
            start = time.perf_counter()
            for _ in range(steps):
                if actor is None:
                    action = sequences[index]
                else:
                    inputs = TensorDict(obs, batch_size=[u.num_envs])
                    if timer:
                        with timer.scope("policy_inference"):
                            action = actor(inputs)
                    else:
                        action = actor(inputs)
                obs, _, _, _, _ = env.step(action)
                index += 1
            sync(u.device)
            return (time.perf_counter() - start) * 1000 / steps

        block(args.warmup)
        rows = []
        for repeat in range(args.repeats):
            before = gpu_state(u.device)
            plain = block(args.steps)
            timer = Split(u.device)
            with ExitStack() as stack:
                hook_steps(stack, u, timer)
                e2e = block(args.steps, timer)
            split = {key: timer.ms[key] / args.steps for key in labels if key != "other"}
            split["other"] = e2e - sum(split.values())
            rows.append(dict(repeat=repeat, plain_ms=plain, instrumented_ms=e2e, **split,
                             calls=dict(timer.calls), before=before, after=gpu_state(u.device)))
            if renderer is not None:
                rows[-1]["fast_cameras"] = {
                    name: {"masked_draws_total": renderer.cameras[u.scene.sensors[name]].masked_draws,
                           "full_frames_requested": renderer.cameras[u.scene.sensors[name]].raw_reader}
                    for name in ("side_camera", "wrist_camera")
                }
            print(policy, repeat, f"plain {plain:.2f} instrumented {e2e:.2f} ms", flush=True)
        summary = {key: distribution([r[key] for r in rows]) for key in ["plain_ms", "instrumented_ms", *labels]}
        summary["overhead_vs_plain_pct"] = 100 * (summary["instrumented_ms"]["mean"] / summary["plain_ms"]["mean"] - 1)
        result = dict(renderer=args.renderer, task=args.task, env_count=u.num_envs, bank=str(args.bank), seed=args.seed, policy=policy,
                      checkpoint=checkpoint, gpu=gpu_state(u.device), policy_step_s=u.step_dt,
                      warmup=args.warmup, steps_per_repeat=args.steps, repeats=rows, summary_ms=summary,
                      components="Exclusive wall times. DINO is the backbone only. Observations include preprocessing. "
                                 "Reset includes _reset_idx and sim.forward. Other is the instrumented residual. "
                                 "Plain includes deterministic inference for trained only, no split hooks.")
        (args.out / f"{policy}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--renderer", choices=["stock", "fast"], default="stock")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--steps", type=int, default=20)
    args = p.parse_args()
    if args.checkpoint:
        args.checkpoint = args.checkpoint.resolve(strict=True)
    if min(args.warmup, args.steps, args.repeats) < 1:
        raise ValueError("Timing requires positive warm-up, steps and repeats.")
    if args.renderer == "fast" and args.task != RGB:
        p.error("--renderer fast requires the RGB task")
    with task_env(args) as env, ExitStack() as hooks:
        run(env, args, hooks)
