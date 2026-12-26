"""Identical pre-solve input replay, with the stock rollout advancing independently."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import warp as wp
from tensordict import TensorDict
from mujoco_warp._src import solver, types
from common import gpu_state, parser, sync, task_env
from bench.steps import actor_from_checkpoint
from reference.physics_path import model_info
from src.physics import installed
from src.physics.fused import unsupported


WORLD_IN = ("ne", "nf", "nefc", "M", "qacc_smooth", "qacc_warmstart", "qfrc_smooth")
ROW_IN = ("J", "D", "aref", "pos", "type", "id", "frictionloss")
WORLD_OUT = ("qacc", "qfrc_constraint", "solver_niter", "overflow")
EFC_OUT = ("force", "state", "Ma")
QUANTITIES = (
    "qacc",
    "qfrc_constraint",
    "force",
    "solver_niter",
    "cost",
    "Ma",
    "state",
    "overflow",
)


def tensors(data):
    return {
        **{k: getattr(data, k) for k in WORLD_IN + WORLD_OUT},
        **{k: getattr(data.efc, k) for k in ROW_IN + EFC_OUT},
    }


def copy_data(data):
    # These are every mutable input, output and potential alias used by the live solve.
    # The immutable model and unused sleeping/elliptic branches stay shared.
    return replace(
        data,
        **{k: wp.clone(getattr(data, k)) for k in WORLD_IN + WORLD_OUT},
        efc=replace(
            data.efc, **{k: wp.clone(getattr(data.efc, k)) for k in ROW_IN + EFC_OUT}
        ),
    )


class Replay:
    def __init__(self, m, source, fn, arm):
        self.data = copy_data(source)
        self.views = tensors(self.data)
        with installed(m, self.data, arm):
            # Use independent graph allocations and scratch per arm. Replays copy identical
            # captured bytes before launch. Warp's internal side stream is joined in _solve.
            with wp.ScopedCapture(device=source.qacc.device) as capture:
                fn(m, self.data)
        self.graph = capture.graph

    def run(self, before):
        for name, dst in self.views.items():
            wp.copy(dst, before[name])
        wp.capture_launch(self.graph)


def arrays(data, idx, cap, keys):
    views = tensors(data)
    # Read only the leading live range. The final row mask is per world.
    out = {}
    for k in keys:
        t = wp.to_torch(views[k])
        if k in ROW_IN + ("force", "state"):
            t = t[:, :cap]
        out[k] = t[idx].cpu().numpy()
    return out


def cost(mats, inp, acceleration):
    # solver._warmstart_cost and _eval_constraint. The smooth quadratic can be
    # written 0.5*(a-M^-1 f).T M (a-M^-1 f), even when qacc_smooth is skipped.
    a = acceleration[:, : mats.shape[-1]]
    smooth = np.linalg.solve(mats, inp["qfrc_smooth"][:, : a.shape[1], None])[..., 0]
    delta = a - smooth
    gauss = np.float32(0.5) * np.einsum("bi,bij,bj->b", delta, mats, delta)
    residual = (inp["J"][:, :, : a.shape[1]] @ a[:, :, None])[..., 0] - inp["aref"]
    d, loss = inp["D"], inp["frictionloss"]
    threshold = loss / np.where(d != 0, d, np.float32(types.MJ_MINVAL))
    quadratic = np.float32(0.5) * d * residual * residual
    friction = np.where(
        residual <= -threshold,
        -loss * (np.float32(0.5) * threshold + residual),
        np.where(
            residual >= threshold,
            -loss * (np.float32(0.5) * threshold - residual),
            quadratic,
        ),
    )
    row = np.arange(d.shape[1])[None, :]
    terms = np.where(
        row < inp["ne"][:, None],
        quadratic,
        np.where(
            row < (inp["ne"] + inp["nf"])[:, None],
            friction,
            np.where(residual < 0, quadratic, 0),
        ),
    )
    return gauss + np.sum(np.where(row < inp["nefc"][:, None], terms, 0), axis=1)


def measure(args):
    with task_env(args) as env, torch.inference_mode():
        u = env.unwrapped
        b = u.sim.backend_manager.backend
        m, d = b.solver.mjw_model, b.solver.mjw_data
        reason = unsupported(m, d)
        if reason:
            raise RuntimeError(f"Cannot gate a fallback: {reason}")
        res = dict(
            task=args.task,
            gpu=gpu_state(args.device),
            seed=args.seed,
            candidate=args.candidate,
            reference_steps=args.capture_steps,
        )
        source_solve = solver.solve
        graphs = {}
        rng = np.random.default_rng(8421)
        rows, cols = m.M_hinit_i.numpy(), m.M_colind.numpy()
        topology = {
            k: getattr(m, k).numpy()
            for k in (
                "M_hinit_i",
                "M_colind",
                "M_rownnz",
                "M_rowadr",
                "M_mulm_rowadr",
                "M_mulm_entry",
            )
        }
        np.savez(args.out / "topology.npz", **topology)
        for policy in ("random", "trained"):
            folder = args.out / policy
            folder.mkdir(exist_ok=True)
            obs, _ = env.reset(seed=args.seed)
            gen = torch.Generator().manual_seed(123)
            actor = None
            if policy == "trained":
                actor, res["checkpoint"] = actor_from_checkpoint(
                    args.task,
                    args.checkpoint,
                    TensorDict(obs, batch_size=[u.num_envs]),
                    u.action_manager.total_action_dim,
                    u.device,
                )
            for step in range(1, max(args.capture_steps) + 1):
                if actor is None:
                    action = (
                        2
                        * torch.rand(
                            (u.num_envs, u.action_manager.total_action_dim),
                            generator=gen,
                        )
                        - 1
                    ).to(u.device)
                else:
                    action = actor(TensorDict(obs, batch_size=[u.num_envs]))
                with ExitStack() as hooks:
                    if step in args.capture_steps:
                        # Preserve the normal operations, allowing an input snapshot between
                        # construction and solve only on these policy steps.
                        hooks.enter_context(
                            patch.object(
                                type(b), "_launch", lambda backend, key, fn: fn()
                            )
                        )
                        substep = 0

                        def capture(model, data):
                            nonlocal substep
                            substep += 1
                            if model is not m or data is not d:
                                raise RuntimeError(
                                    "Unexpected solver model/data in rollout"
                                )
                            if not graphs:
                                res["model"] = model_info(m, d)
                                # These graphs never write into the rollout.
                                for arm in ("stock", "fast"):
                                    graphs[arm] = Replay(
                                        m,
                                        d,
                                        source_solve,
                                        args.candidate if arm == "fast" else arm,
                                    )
                            before = tensors(d)
                            # Both stock launches start from all original pre-solve bytes.
                            graphs["stock"].run(before)
                            ref = graphs["stock"].data
                            it = ref.solver_niter.numpy()
                            ids = np.flatnonzero(
                                (it >= 8) | (rng.random(u.num_envs) < 0.25)
                            )
                            if not ids.size:
                                return source_solve(m, d)
                            idx = torch.as_tensor(ids, device=u.device)
                            cap = min(d.njmax, int(d.nefc.numpy()[ids].max()))
                            inputs = arrays(d, idx, cap, WORLD_IN + ROW_IN)
                            outputs = {}
                            keys = WORLD_OUT + EFC_OUT
                            outputs["stock"] = arrays(ref, idx, cap, keys)
                            graphs["stock"].run(before)
                            outputs["repeat"] = arrays(ref, idx, cap, keys)
                            graphs["fast"].run(before)
                            outputs["fast"] = arrays(
                                graphs["fast"].data, idx, cap, keys
                            )
                            mats = np.zeros((len(ids), m.nv, m.nv), np.float32)
                            mats[:, rows, cols] = inputs["M"]
                            mats[:, cols, rows] = inputs["M"]
                            for values in outputs.values():
                                values["cost"] = cost(mats, inputs, values["qacc"])
                            np.savez_compressed(
                                folder / f"s{step:03d}_t{substep:02d}.npz",
                                world=ids,
                                **inputs,
                                **{
                                    arm + "_" + k: v
                                    for arm, vals in outputs.items()
                                    for k, v in vals.items()
                                },
                            )
                            return source_solve(m, d)

                        hooks.enter_context(patch.object(solver, "solve", capture))
                    obs, *_ = env.step(action)
                if step in args.capture_steps:
                    assert substep == u.cfg.decimation * b.num_substeps, substep
                    print(
                        f"Captured {policy} step {step} x {substep} solver inputs",
                        flush=True,
                    )
        sync(u.device)
        (args.out / "capture.json").write_text(json.dumps(res, indent=2))


def evaluate(out):
    report = {}
    failures = []
    for policy in ("random", "trained"):
        errors = defaultdict(list)
        worst = {}
        worlds = defaultdict(int)
        matches = defaultdict(int)
        for path in sorted((out / policy).glob("s*_t*.npz")):
            with np.load(path) as z:
                world = z["world"]
                nefc = z["nefc"]
                niter = z["stock_solver_niter"]
                for key in QUANTITIES:
                    a = z["stock_" + key].astype(np.float64).reshape(len(world), -1)
                    for cmp in ("repeat", "fast"):
                        b = z[cmp + "_" + key].astype(np.float64).reshape(a.shape)
                        diff = np.abs(a - b)
                        scale = np.maximum(np.abs(a), np.abs(b))
                        rel = np.divide(
                            diff, scale, out=np.zeros_like(diff), where=scale != 0
                        )
                        for stratum, idx in (("hard", niter >= 8), ("rest", niter < 8)):
                            if not np.any(idx):
                                continue
                            tag = (stratum, key, cmp)
                            mask = np.broadcast_to(idx[:, None], diff.shape)
                            if key in ("force", "state"):
                                mask = mask & (
                                    np.arange(a.shape[1])[None, :] < nefc[:, None]
                                )
                            if not mask.any():
                                continue
                            for stat, values in (("abs", diff), ("rel", rel)):
                                ev = values[mask]
                                errors[tag + (stat,)].append(ev)
                                if ev.max() > worst.get(tag + (stat,), {}).get(
                                    "error", -1
                                ):
                                    i, j = np.unravel_index(
                                        np.where(mask, values, -1).argmax(), a.shape
                                    )
                                    worst[tag + (stat,)] = dict(
                                        error=float(values[i, j]),
                                        sample=path.name,
                                        world=int(world[i]),
                                        index=int(j),
                                        nefc=int(nefc[i]),
                                        stock_niter=int(niter[i]),
                                        stock=float(a[i, j]),
                                        other=float(b[i, j]),
                                    )
                            if key == "solver_niter":
                                matches[stratum, cmp] += int(np.sum(diff[mask] == 0))
                                if cmp == "repeat":
                                    worlds[stratum] += int(idx.sum())
        report[policy] = {}
        for s in ("rest", "hard"):
            if not worlds[s]:
                raise RuntimeError(f"No samples from {policy} {s}")
            result = dict(
                world_substeps=worlds[s],
                iteration_match={
                    c: matches[s, c] / worlds[s] for c in ("repeat", "fast")
                },
                quantities={},
            )
            for key in QUANTITIES:
                qr = {}
                for c in ("repeat", "fast"):
                    qr[c] = {}
                    for stat in ("abs", "rel"):
                        tag = (s, key, c, stat)
                        values = np.concatenate(errors[tag])
                        if not np.isfinite(values).all():
                            raise ValueError(f"Nonfinite {policy} {tag}")
                        qr[c][stat] = dict(
                            zip(
                                ("median", "p99", "max"),
                                np.percentile(values, [50, 99, 100]).tolist(),
                            )
                        )
                        qr[c][stat]["worst"] = worst[tag]
                for stat in ("abs", "rel"):
                    if qr["fast"][stat]["p99"] > 2 * qr["repeat"][stat]["p99"]:
                        failures.append([policy, s, key, stat])
                result["quantities"][key] = qr
            report[policy][s] = result
    report["p99_failures"] = failures
    report["p99_pass"] = not failures
    (out / "result.json").write_text(json.dumps(report, indent=2))
    print(
        "Identical-input p99 gate", "FAIL" if failures else "PASS", failures, flush=True
    )
    return not failures


if __name__ == "__main__":
    p = parser(__doc__)
    p.set_defaults(num_envs=256)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--capture-steps", type=int, nargs="+", default=[25, 85])
    p.add_argument("--candidate", choices=("world", "fast"), default="fast")
    a = p.parse_args()
    a.checkpoint = a.checkpoint.resolve(strict=True)
    measure(a)
    raise SystemExit(0 if evaluate(a.out) else 2)
