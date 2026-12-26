"""Extend a round-one recording with a companion capture of native renderer and vision inputs."""
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from common import OUT, RGB, gpu_state, parser, task_env

VIEWS = ("side_camera", "wrist_camera")
LIGHTS = ("active", "type", "cast_shadow", "position", "orientation", "color")
VISION = ("sigma_px", "noise_std", "occlusion_share", "occlusion_mask", "occlusion_paint", "frozen")


def dino_term(u):
    return next(cfg.func for cfg in u.observation_manager._group_obs_term_cfgs["dino"]
                if hasattr(cfg.func, "_features"))


def capture(env, archive, meta, args):
    u = env.unwrapped
    env.reset(seed=meta["env_seed"])
    term = dino_term(u)
    cameras = [u.scene.sensors[name] for name in VIEWS]
    model = cameras[0]._renderer.backend.model
    steps = set(meta["image_steps"])
    actions = torch.as_tensor(archive["action"], device=args.device)
    for step, action in enumerate(actions, 1):
        env.step(action)
        if step not in steps:
            continue
        row = {"body_q": cameras[0]._renderer.backend.state_0.body_q.numpy(),
               "shape_color": model.shape_color.numpy(), "gain": term.gain.cpu().numpy()}
        for key in VISION:
            row[key] = getattr(term.degradation, key).cpu().numpy()
        for name, cam in zip(VIEWS, cameras):
            data = cam._render_data
            row[name + "_native_tf"] = data.camera_transforms.numpy()
            row[name + "_image"] = cam._data.output["rgb"].torch[:, :, :, :3].cpu().numpy()
            ctx = cam._renderer.newton_sensor._render_context
            for key in LIGHTS:
                row[name + "_light_" + key] = getattr(ctx, "_lights_" + key).numpy()
        np.savez_compressed(args.out / f"scene_{step:03}.npz", **row)
        print(f"Captured companion scene at recorded action {step}", flush=True)
    (args.out / "capture.json").write_text(json.dumps(
        dict(reference=str(args.reference), steps=sorted(steps), bank_sha256=meta["bank_sha256"],
             device=gpu_state(args.device), fields=list(row), num_envs=meta["env_count"],
             note="Independent rollout of the archived actions. The original archive did not store colors, "
                  "native body transforms, lights or vision masks. Companion replay and original-state replay "
                  "are scored separately."), indent=2))


if __name__ == "__main__":
    p = parser(__doc__)
    p.set_defaults(task=RGB, num_envs=64)
    p.add_argument("--reference", type=Path, default=OUT / "pinned_ref_a")
    a = p.parse_args()
    a.reference = a.reference.resolve()
    meta = json.loads((a.reference / "result.json").read_text())
    if a.num_envs != meta["env_count"] or a.task != meta["task"]:
        p.error("environment and world count must match the archive")
    with np.load(a.reference / "rollout.npz") as z, task_env(a) as e, torch.inference_mode():
        capture(e, z, meta, a)
