"""Seeded reference trajectory with physical endpoints and post-reset policy-visible states."""
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
import json
from unittest.mock import patch

import mujoco_warp
import numpy as np
import torch
import warp as wp

from common import RGB, gpu_state, parser, sync, task_env
from constants import export_constants, host


def state(u):
    robot, peg = u.scene["robot"].data, u.scene["rod"].data
    d = u.sim.backend_manager.backend.solver.mjw_data
    fields = dict(joint_pos=robot.joint_pos, joint_vel=robot.joint_vel, peg_pos_w=peg.root_pos_w,
                  peg_quat_xyzw=peg.root_quat_w, peg_lin_vel_w=peg.root_lin_vel_w, peg_ang_vel_w=peg.root_ang_vel_w,
                  qpos=d.qpos, qvel=d.qvel, qacc_warmstart=d.qacc_warmstart, ctrl=d.ctrl,
                  bank_slot=u.event_manager.get_term_cfg("reset_positioning").func.sampled_slots)
    for camera in ("side_camera", "wrist_camera"):
        if camera in u.scene.sensors:
            data = u.scene[camera].data
            fields[camera + "_pos_w"] = data.pos_w
            fields[camera + "_quat_xyzw"] = data.quat_w_world
    return fields


def append(store, fields):
    for key, value in fields.items():
        store[key].append(host(value).copy())


def contact_rows(solver, device):
    """Read back active MJWarp contacts and decode the six-dimensional wrench in world axes."""
    d = solver.mjw_data
    n = int(d.nacon.numpy()[0])
    if not 0 <= n <= d.naconmax:
        raise ValueError(f"contact pool overflow: nacon={n}, naconmax={d.naconmax}")
    ids = wp.array(np.arange(n, dtype=np.int32), device=device)
    forces = wp.zeros(n, dtype=wp.spatial_vector, device=device)
    if n:
        with wp.ScopedDevice(device):
            mujoco_warp.contact_force(solver.mjw_model, d, ids, True, forces)
    result = {f: host(getattr(d.contact, f))[:n].copy() for f in ("worldid", "geom", "pos")}
    result["wrench_w"] = forces.numpy().copy()
    return result


def main():
    p = parser(__doc__)
    p.set_defaults(task=RGB, num_envs=64)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--image-stride", type=int, default=10)
    p.add_argument("--image-envs", type=int, default=4)
    p.add_argument("--action-seed", type=int, default=123)
    args = p.parse_args()
    if min(args.num_envs, args.image_stride, args.image_envs) < 1 or args.steps < 0 or args.image_envs > args.num_envs:
        p.error("steps must be nonnegative; other counts must be positive and image-envs cannot exceed num_envs")
    dense, contacts, image_steps = defaultdict(list), defaultdict(list), []
    offsets = [0]
    with task_env(args) as env, torch.inference_mode(), ExitStack() as hooks:
        u = env.unwrapped
        obs, _ = env.reset(seed=args.seed)
        gpu = gpu_state(args.device)
        export_constants(u, args.out, gpu)
        print("Exported live model", flush=True)
        append(dense, {"start_" + k: v for k, v in state(u).items()})
        if args.steps:
            # Use the task's own bank packing order so future replay can restore dynamic and fixed assets together.
            from uwlab_tasks.manager_based.manipulation.nist.utils.state_ops import get_reset_state
            slots_cfg = u.event_manager.get_term_cfg("reset_positioning").params["reset_assets"]
            world_ids = torch.arange(u.num_envs, device=args.device)
            append(dense, {"start_reset_state": get_reset_state(u, world_ids, slots_cfg, is_relative=True)})

            # This stock hook runs after dynamics/rewards and before autoreset can clear solver buffers.
            original_post_step = u.recorder_manager.record_post_step

            def record_endpoint():
                original_post_step()
                append(dense, {"pre_autoreset_state": get_reset_state(u, world_ids, slots_cfg, is_relative=True)})
                record_contacts()

            hooks.enter_context(patch.object(u.recorder_manager, "record_post_step", record_endpoint))

        def record_contacts():
            rows = contact_rows(u.sim.backend_manager.backend.solver, args.device)
            append(contacts, rows)
            offsets.append(offsets[-1] + len(rows["worldid"]))
            dense["contact_count"].append(np.bincount(rows["worldid"], minlength=u.num_envs).astype(np.int32))
        source, = u._wrist_wrench_sources.values()
        # The task caches each sensor term's noisy, tared reading when observations are generated.
        wrench_terms = {cfg.func.component: cfg.func for cfg in u.observation_manager._group_obs_term_cfgs["proprio"]
                        if hasattr(cfg.func, "source") and cfg.func.source is source}
        actions = torch.rand((args.steps, u.num_envs, u.action_manager.total_action_dim),
                             generator=torch.Generator(device="cpu").manual_seed(args.action_seed)) * 2 - 1
        acts = actions.to(args.device)
        if args.steps == 0:
            # A reset-only capture is useful when the first solve fails. These rows are explicitly step zero.
            frames = [0]
        else:
            frames = range(1, args.steps + 1)
        for step in frames:
            if step:
                obs, reward, terminated, truncated, _ = env.step(acts[step - 1])
                if len(offsets) != step + 1:
                    raise RuntimeError(f"Expected one pre-autoreset snapshot for step {step}")
                append(dense, state(u))
                append(dense, {"reset_state": get_reset_state(u, world_ids, slots_cfg, is_relative=True)})
                append(dense, dict(action=actions[step - 1], reward=reward, terminated=terminated, truncated=truncated))
            else:
                record_contacts()
            append(dense, dict(wrist_force=source.read(u.common_step_counter)[:, :3],
                               wrist_torque=source.read(u.common_step_counter)[:, 3:],
                               wrist_observed_force=wrench_terms["force"]._out,
                               wrist_observed_torque=wrench_terms["torque"]._out))
            if step == 0 or (step - 1) % args.image_stride == 0 or step == args.steps:
                image_steps.append(step)
                for cam in ("side_camera", "wrist_camera"):
                    if cam in u.scene.sensors:
                        image = u.scene[cam].data.output["rgb"]
                        dense[cam + "_rgb"].append(host(image.torch[:args.image_envs, ..., :3]).copy())
                if "dino" in obs:
                    dense["dino"].append(host(obs["dino"][:args.image_envs].float()).copy())
        sync(args.device)
        result = {k: np.stack(v) for k, v in dense.items()}
        result.update({"contact_" + k: np.concatenate(v) for k, v in contacts.items()})
        result["contact_offsets"] = np.asarray(offsets)
        np.savez_compressed(args.out / "rollout.npz", **result)
        meta = dict(env_count=u.num_envs, task=args.task, gpu=gpu, gpu_end=gpu_state(args.device), steps=args.steps,
                    env_seed=args.seed, action_seed=args.action_seed, bank=str(args.bank),
                    bank_sha256=sha256(args.bank.read_bytes()).hexdigest(), image_steps=image_steps,
                    image_envs=list(range(args.image_envs)), sim_env_count=u.num_envs, contact_steps=list(frames), frame_steps=list(frames),
                    status="reset_only" if args.steps == 0 else "rollout",
                    versions={p: version(p) for p in ("newton", "warp-lang", "mujoco-warp", "torch")},
                    units="Metres, seconds, xyzw for named Newton poses. Wrist force and torque are N and Nm "
                          "in controller base axes; wrist_observed fields include the task's tare and noise.",
                    contact_axes="MJWarp raw geom order, per-point world XYZ force and torque, final solver substep.",
                    alignment="Step 1 follows action 1. pre_autoreset_state and solved contacts are read at the "
                              "stock post-step recorder hook, before automatic resets. All other post-step fields "
                              "are read after env.step returns. A terminated/truncated world then has its new "
                              "episode's Newton state and observations. MJWarp arrays at reset can hold prior values.",
                    reset_assets=list(slots_cfg) if args.steps else None,
                    sizes={p.name: p.stat().st_size for p in args.out.glob("*") if p.suffix in (".npz", ".json")})
        (args.out / "result.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
