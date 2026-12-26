"""Score a fixed RGB actor on the first episode of every world and spot-check its rendered frames."""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from common import RGB, gpu_state, parser, sync, task_env
from steps import actor_from_checkpoint

VIEWS = ("side_camera", "wrist_camera")


def pixel_error(expected, actual, live=None):
    if live is not None:
        expected, actual = expected[live], actual[live]
    if not actual.numel():
        return dict(max=0, mean=0, differing_pixels=0, pixels=0)
    diff = (expected.to(torch.int16) - actual).abs()
    return dict(max=int(diff.max()), mean=float(diff.float().mean()),
                differing_pixels=int(diff.any(dim=-1).sum()), pixels=diff.numel() // 3)


def sample_frames(u):
    states = {}
    for name in VIEWS:
        cam = u.scene.sensors[name]
        sparse = cam._data.output["rgb"].torch[..., :3].clone()
        raw = cam.data.output["rgb"].torch[..., :3].clone()
        states[name] = (sparse, raw)
    return states


def check_render(u, views, live):
    """Compare consumed rows and completed public images with a stock render at these poses."""
    result = {}
    for name, (sparse, raw) in views.items():
        cam = u.scene.sensors[name]
        cam._renderer.render(cam._render_data)
        expected = cam._data.output["rgb"].torch[..., :3]
        mask = live[name]
        result[name] = dict(consumed=pixel_error(expected, sparse, mask),
                            frozen_before_raw=pixel_error(expected, sparse, ~mask),
                            public_raw=pixel_error(expected, raw))
    return result


@torch.inference_mode()
def run(env, a):
    u = env.unwrapped
    pending = torch.ones(u.num_envs, device=u.device, dtype=torch.bool)
    success = torch.zeros_like(pending)
    finish_step = torch.zeros(u.num_envs, device=u.device, dtype=torch.int32)
    nonfinite = Counter()
    checkpoints = []
    impl = None
    with ExitStack() as context:
        obs, _ = env.reset(seed=a.seed)
        if a.renderer == "fast":
            from src.render import fast_renderer
            impl = context.enter_context(fast_renderer(u))
        from uwlab_tasks.manager_based.manipulation.nist.utils.state_ops import get_reset_state
        reset_term = u.event_manager.get_term_cfg("reset_positioning")
        slots = reset_term.func.sampled_slots.cpu().numpy().copy()
        initial = get_reset_state(u, torch.arange(u.num_envs, device=u.device),
                                  reset_term.params["reset_assets"], is_relative=True)
        pose_hash = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
        start_hash = hashlib.sha256(slots.tobytes()).hexdigest()
        actor, meta = actor_from_checkpoint(a.task, a.checkpoint, TensorDict(obs, batch_size=[u.num_envs]),
                                           u.action_manager.total_action_dim, u.device)
        term_cfg, = [cfg for cfg in u.observation_manager._group_obs_term_cfgs["dino"]
                     if hasattr(cfg.func, "_features")]
        camera_columns = {cam.name: i for i, cam in enumerate(term_cfg.params["sensor_cfgs"])}
        for step in range(1, a.steps + 1):
            action = actor(TensorDict(obs, batch_size=[u.num_envs]))
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            finish_step.masked_fill_(pending & done, step)
            success |= pending & done & u.termination_manager.get_term("success")
            pending &= ~done
            for name, value in {"action": action, "reward": reward, **obs}.items():
                if value.is_floating_point():
                    lo, hi = torch.aminmax(value)
                    nonfinite[name] += int(~(lo.isfinite() & hi.isfinite()))
            if step == 1 or step % a.check_every == 0 or step == a.steps:
                live = {name: ~term_cfg.func.degradation.frozen[:, col] for name, col in camera_columns.items()}
                masked_draws = {name: impl.cameras[u.scene.sensors[name]].masked_draws
                                for name in VIEWS} if impl is not None else {}
                frames = sample_frames(u)
                context.close()
                result = check_render(u, frames, live)
                if a.renderer == "fast" and step < a.steps:
                    impl = context.enter_context(fast_renderer(u))
                checkpoints.append(dict(step=step, image=result, masked_draws_since_sample=masked_draws, gpu=gpu_state(a.device)))
                print(f"step {step} first episodes finished {int((~pending).sum())} "
                      f"successes {int(success.sum())}, image differences {result}", flush=True)
    sync(a.device)
    np.savez_compressed(a.out / "episodes.npz", slot=slots, first_done_step=finish_step.cpu().numpy(),
                        success=success.cpu().numpy())
    row = dict(task=a.task, renderer=a.renderer, policy=meta, start_bank_slot_sha256=start_hash,
               start_poses_sha256=pose_hash,
               world_count=u.num_envs, steps=a.steps, finished=int((~pending).sum()), successes=int(success.sum()),
               nonfinite_steps_by_tensor=dict(nonfinite), samples=checkpoints, gpu=gpu_state(a.device))
    (a.out / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    if a.renderer == "fast" and not all(
        sum(cp["masked_draws_since_sample"][name] for cp in checkpoints) > 0 for name in VIEWS
    ):
        raise RuntimeError("Fast renderer did not execute masked draws for both cameras")
    if any(row[k]["differing_pixels"] for cp in checkpoints for row in cp["image"].values()
           for k in ("consumed", "public_raw")):
        raise RuntimeError("Same-state stock comparison failed. See the sampled pixels in result.json.")
    if pending.any() or any(nonfinite.values()):
        raise RuntimeError(f"Incomplete first episodes {int(pending.sum())}, nonfinite steps {dict(nonfinite)}")


if __name__ == "__main__":
    p = parser(__doc__)
    p.set_defaults(task=RGB)
    p.add_argument("--renderer", choices=["stock", "fast"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--check-every", type=int, default=50)
    a = p.parse_args()
    a.checkpoint = a.checkpoint.resolve(strict=True)
    if a.task != RGB or min(a.steps, a.check_every) < 1:
        p.error("the RGB task and positive step counts are required")
    with task_env(a) as env:
        run(env, a)
