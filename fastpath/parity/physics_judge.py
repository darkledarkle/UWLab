"""Record terminal state before autoreset and wrist magnitudes for first episodes."""

from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tensordict import TensorDict
import warp as wp

from bench.steps import actor_from_checkpoint
from common import gpu_state, parser, task_env
from src.physics import installed
from src.physics.fused import unsupported


def run(a):
    from uwlab_tasks.manager_based.manipulation.nist.mdp.wrist_ft import (
        _external_wrench,
    )
    from uwlab_tasks.manager_based.manipulation.nist.utils.state_ops import (
        get_reset_state,
    )

    with task_env(a) as env, torch.inference_mode():
        u = env.unwrapped
        obs, _ = env.reset(seed=a.seed)
        b = u.sim.backend_manager.backend
        m, d = b.solver.mjw_model, b.solver.mjw_data
        assert not unsupported(m, d)
        term = u.event_manager.get_term_cfg("reset_positioning")
        starts = dict(
            bank_slot=term.func.sampled_slots.cpu().numpy(),
            reset_state=get_reset_state(
                u,
                torch.arange(u.num_envs, device=u.device),
                term.params["reset_assets"],
                is_relative=True,
            )
            .cpu()
            .numpy(),
        )
        starts.update(
            {
                k: getattr(d, k).numpy()
                for k in ("qpos", "qvel", "qacc_warmstart", "ctrl")
            }
        )
        np.savez_compressed(a.out / "starts.npz", **starts)
        first = a.out.parent / "stock_01/starts.npz"
        with np.load(first) as ref:
            for k, x in starts.items():
                if (
                    x.shape != ref[k].shape
                    or x.dtype != ref[k].dtype
                    or x.tobytes() != ref[k].tobytes()
                ):
                    raise ValueError(f"Byte mismatch at start: {k}")
                print(
                    "Start byte match", k, sha256(x.tobytes()).hexdigest(), flush=True
                )
        actor, ckpt = actor_from_checkpoint(
            a.task,
            a.checkpoint,
            TensorDict(obs, batch_size=[u.num_envs]),
            u.action_manager.total_action_dim,
            u.device,
        )
        manager = u.termination_manager
        pc = manager.get_term_cfg("progress_context")
        context = pc.func
        thresholds = {
            k: v
            for k, v in pc.params.items()
            if k in ("orient_thresh", "xy_thresh", "z_thresh", "z_min")
        }
        definition = dict(
            success=manager.get_term_cfg("success").func.__name__,
            terms=manager.active_terms,
            thresholds=thresholds,
            first_episode="Initial reset through first termination or timeout inclusive, observed through step 300.",
            errors="Lateral xy distance, signed z depth and symmetry-aware angle from live progress_context. Position norm = hypot(xy,z).",
        )
        print("Live first-episode success definition", definition, flush=True)
        n = u.num_envs
        device = u.device
        # Evaluate the same wrench kernel into private storage. Reading the public cache
        # here would change the observations produced after auto-reset.
        (source,) = u._wrist_wrench_sources.values()
        wrench_buffer = wp.zeros_like(source.buffer)
        wrench = wp.to_torch(wrench_buffer)
        alive = torch.ones(n, device=device, dtype=torch.bool)
        ends = torch.zeros(n, device=device, dtype=torch.int32)
        success = torch.zeros_like(alive)
        errors = torch.zeros(n, 3, device=device)
        forces = torch.empty(300, n, device=device)
        torques = torch.empty_like(forces)
        nonfinite = torch.zeros(300, n, device=device, dtype=torch.bool)
        nonfinite_force = torch.zeros_like(nonfinite)
        nonfinite_io = torch.zeros_like(nonfinite)
        compute = manager.compute
        before = dict(u.physics_counts)
        for_src = {
            k: wp.to_torch(getattr(d, k)).reshape(n, -1)
            for k in ("qpos", "qvel", "qacc", "qfrc_constraint")
        }

        def observe():
            # Read the state before the live solver_blowup term can sanitize it.
            wp.launch(
                _external_wrench,
                dim=n,
                inputs=source.inputs,
                outputs=[wrench_buffer],
                device=device,
            )
            forces[index] = torch.linalg.vector_norm(wrench[:, :3], dim=1)
            torques[index] = torch.linalg.vector_norm(wrench[:, 3:], dim=1)
            nonfinite_force[index] = ~torch.isfinite(wrench).all(dim=1)
            for x in for_src.values():
                nonfinite[index] |= ~torch.isfinite(x).all(dim=1)
            for asset in u.scene.rigid_objects.values():
                state = wp.to_torch(asset.data.root_state_w).reshape(n, -1)
                nonfinite[index] |= ~torch.isfinite(state).all(1)
            robot = wp.to_torch(u.scene["robot"].data.body_state_w).reshape(n, -1)
            nonfinite[index] |= ~torch.isfinite(robot).all(1)
            done = compute()
            errors[alive] = torch.stack(
                (context.xy_distance, context.z_distance, context.orient_err), dim=1
            )[alive]
            success[alive] = manager.get_term("success")[alive]
            return done

        with installed(m, d, a.solver), patch.object(manager, "compute", observe):
            b.invalidate_graph()
            for index in range(300):
                action = actor(TensorDict(obs, batch_size=[n]))
                obs, reward, done, trunc, _ = env.step(action)
                for x in [action, reward, *obs.values()]:
                    if isinstance(x, torch.Tensor) and x.is_floating_point():
                        nonfinite_io[index] |= ~torch.isfinite(x.reshape(n, -1)).all(1)
                ending = alive & (done | trunc)
                ends[ending] = index + 1
                alive &= ~(done | trunc)
            b.invalidate_graph()
        np.savez_compressed(
            a.out / "episodes.npz",
            **{
                k: v.cpu().numpy()
                for k, v in dict(
                    ends=ends,
                    success=success,
                    errors=errors,
                    force=forces,
                    torque=torques,
                    nonfinite=nonfinite,
                    nonfinite_force=nonfinite_force,
                    nonfinite_io=nonfinite_io,
                ).items()
            },
        )
        counts = {k: v - before[k] for k, v in u.physics_counts.items()}
        result = dict(
            pid=os.getpid(),
            gpu=gpu_state(device),
            arm=a.solver,
            checkpoint=ckpt,
            seed=a.seed,
            definition=definition,
            success=int(success.sum()),
            censored=int(alive.sum()),
            physics_counts=counts,
            nonfinite_state=int(nonfinite.sum()),
            nonfinite_wrench=int(nonfinite_force.sum()),
            nonfinite_io=int(nonfinite_io.sum()),
        )
        (a.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print("First episodes", result, flush=True)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--solver", choices=("stock", "fast", "world"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    run(args)
