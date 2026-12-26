"""Measure trained-policy inference on live bank-reset observations. Does not step the simulator."""
import json
import time
from pathlib import Path

import torch
from common import gpu_state, parser, sync, task_env
from steps import actor_from_checkpoint, distribution
from tensordict import TensorDict


def run(env, args):
    raw, _ = env.reset(seed=args.seed)
    u = env.unwrapped
    obs = TensorDict(raw, batch_size=[u.num_envs])
    actor, checkpoint = actor_from_checkpoint(args.task, args.checkpoint, obs, u.action_manager.total_action_dim, u.device)
    split = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            actor(obs)
        sync(u.device)
        for repeat in range(args.repeats):
            before = gpu_state(u.device)
            sync(u.device)
            start = time.perf_counter()
            for _ in range(args.steps):
                action = actor(obs)
            sync(u.device)
            elapsed_ms = 1000 * (time.perf_counter() - start) / args.steps
            split.append(dict(repeat=repeat, inference_ms=elapsed_ms, before=before, after=gpu_state(u.device)))
        if not torch.isfinite(action).all():
            raise ValueError("Trained policy produced nonfinite actions")
    result = dict(task=args.task, env_count=u.num_envs, gpu=gpu_state(u.device), seed=args.seed, bank=str(args.bank),
                  checkpoint=checkpoint, warmup=args.warmup, calls_per_repeat=args.steps, repeats=split,
                  inputs={k: {"shape":list(v.shape), "dtype":str(v.dtype)} for k,v in obs.items()},
                  mode="deterministic actor only; real reset observation reused across calls; env.step not called",
                  rms_action=action.square().mean().sqrt().item(),
                  summary_ms=distribution([r["inference_ms"] for r in split]))
    (args.out / "policy.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--warmup", type=int, default=16)
    args = p.parse_args()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    with task_env(args) as env:
        run(env, args)
