"""Replay-level physics verifier: open-loop replay of reference actions from identical starts.

A reference arm records, from env.reset(seed), the trained actor's actions for H policy steps and the
observables below. Each candidate arm resets to the same starts, replays those actions open loop and is
scored by its divergence from the reference trajectory. Repeated replays of the reference arm itself give
the noise yardstick.

Observables are read only through the Isaac Lab env interface (articulation / rigid-object data and the
JointWrenchSensor), so a reference recorded on another backend (e.g. PhysX) can be loaded with --ref:
  joint_pos (robot), peg_pos / peg_quat (asset "rod"), wrist_force / wrist_torque (sensor "wrist_ft", wrist_3_link),
all sampled after physics and before auto-reset (inside termination_manager.compute) every policy step.

Arms: "<solver>[:<fault>]", solver in stock|fast|world, fault in none|tol10|iter3|fric05 (faults write
MuJoCo-Warp model fields; that is how they are planted, not how they are measured). A process-level
--step_path installs a fastpath/src/step stage for every arm of the run.

  python fastpath/verify/replay.py --arms stock stock stock stock:tol10 stock:fric05 fast world --out DIR
writes DIR/reference.npz (unless --ref given), DIR/arms.json after every arm, DIR/verdict.json at the end.
"""
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from common import parser, task_env

FIELDS = ("joint_pos", "peg_pos", "peg_quat", "wrist_force", "wrist_torque")
HORIZONS = (10, 20, 30)


def T(x):
    import warp as wp
    return x if isinstance(x, torch.Tensor) else wp.to_torch(x)


class Observables:
    """Backend-neutral reads through the env interface."""

    def __init__(self, u):
        self.robot = u.scene["robot"]
        self.peg = u.scene["rod"]
        self.ft = u.scene["wrist_ft"]
        self.body = self.ft.find_bodies("wrist_3_link")[0][0]

    def read(self):
        d = self.robot.data
        return dict(
            joint_pos=T(d.joint_pos).clone(),
            peg_pos=(T(self.peg.data.root_pos_w) - self.peg_origin).clone(),
            peg_quat=T(self.peg.data.root_quat_w).clone(),
            wrist_force=T(self.ft.data.force)[:, self.body].clone(),
            wrist_torque=T(self.ft.data.torque)[:, self.body].clone(),
        )

    def bind(self, u):
        self.peg_origin = u.scene.env_origins.clone()


def quat_angle(a, b):
    """Rotation angle between unit quaternions, independent of wxyz/xyzw order; the half-chord form keeps
    precision near zero (arccos of the dot is quantised at ~0.7 mrad in float32)."""
    a, b = a.double(), b.double()
    b = b * torch.sign((a * b).sum(-1, keepdim=True) + 1e-30)
    return (4 * torch.atan2(torch.linalg.vector_norm(a - b, dim=-1), torch.linalg.vector_norm(a + b, dim=-1))).float()


def rollout(env, obs_reader, seed, horizon, actions=None, actor=None):
    """Reset, then H steps. Returns starts, actions, per-step observables [H,n,...], first done step (H+1 = none)."""
    from tensordict import TensorDict
    u = env.unwrapped
    # Same starts on every in-process reset: the success-guided reset sampler would otherwise re-weight
    # bank slots by the outcomes of the previous rollout. Sample uniformly and record no outcomes.
    sampler = u.event_manager.get_term_cfg("reset_positioning").func
    sampler.sampled_slots[:] = -1
    torch.manual_seed(seed)
    with patch.object(sampler, "sgs", False):
        obs, _ = env.reset(seed=seed)
    obs_reader.bind(u)
    starts = obs_reader.read()
    n = u.num_envs
    traj = {k: [] for k in FIELDS}
    acts = []
    done_at = torch.full((n,), horizon + 1, dtype=torch.int32, device=u.device)
    manager = u.termination_manager
    compute = manager.compute

    def observe():
        out = compute()
        for k, v in obs_reader.read().items():
            traj[k].append(v)
        return out

    with patch.object(manager, "compute", observe), torch.inference_mode():
        for t in range(horizon):
            a = actions[t] if actions is not None else actor(TensorDict(obs, batch_size=[n]))
            acts.append(a.clone())
            obs, _, term, trunc, _ = env.step(a)
            ended = (term | trunc) & (done_at > horizon)
            done_at[ended] = t + 1
    return starts, torch.stack(acts), {k: torch.stack(v) for k, v in traj.items()}, done_at


def divergence(ref, ref_done, cand, cand_done, horizon):
    """Per-env errors up to the first done step of either run (steps after an auto-reset are excluded)."""
    # Observation t is taken after step t+1, before auto-reset; done_at is the 1-based step that ended
    # the episode (horizon+1 = none). Observation t is valid while t+1 <= done step of both runs.
    end = torch.minimum(ref_done, cand_done)
    t = torch.arange(horizon, device=end.device)[:, None]
    valid = t < end[None]  # [H, n]
    e = dict(
        peg_pos_mm=1000 * torch.linalg.vector_norm(cand["peg_pos"] - ref["peg_pos"], dim=-1),
        peg_angle_mrad=1000 * quat_angle(cand["peg_quat"], ref["peg_quat"]),
        joint_pos_mrad=1000 * (cand["joint_pos"] - ref["joint_pos"]).abs().max(-1).values,
        wrist_force_N=torch.linalg.vector_norm(cand["wrist_force"] - ref["wrist_force"], dim=-1),
        wrist_torque_Nm=torch.linalg.vector_norm(cand["wrist_torque"] - ref["wrist_torque"], dim=-1),
    )
    out = {}
    for h in HORIZONS:
        if h > horizon:
            continue
        m = valid[:h]
        for k, x in e.items():
            x = x[:h]
            if k.startswith("wrist"):  # RMS over valid steps: the wrench is spiky
                per_env = torch.sqrt((x.square() * m).sum(0) / m.sum(0).clamp(min=1))
            else:  # final valid step error for poses
                last = (m.sum(0) - 1).clamp(min=0)
                per_env = x.gather(0, last[None].long())[0]
            keep = m.any(0)
            bad = keep & ~torch.isfinite(per_env)
            out[f"h{h}/{k}/nonfinite_envs"] = int(bad.sum())
            per_env = per_env[keep & torch.isfinite(per_env)]
            q = torch.quantile(per_env.float(), torch.tensor([0.5, 0.9, 0.99], device=per_env.device))
            out[f"h{h}/{k}/mean"] = float(per_env.mean())
            out[f"h{h}/{k}/p50"], out[f"h{h}/{k}/p90"], out[f"h{h}/{k}/p99"] = map(float, q)
    out["nonfinite_envs"] = int((~torch.isfinite(torch.cat([v.reshape(horizon, v.shape[1], -1) for v in cand.values()], -1))).any(-1).any(0).sum())
    out["done_step_mismatch"] = int((ref_done.clamp(max=horizon + 1) != cand_done.clamp(max=horizon + 1)).sum())
    out["valid_envs"] = int(valid.any(0).sum())
    return out


PRIMARY = [f"{k}/{q}" for k in ("peg_pos_mm", "peg_angle_mrad", "joint_pos_mrad", "wrist_force_N", "wrist_torque_Nm")
           for q in ("mean", "p50", "p90")]


def verdict(rows, ref_arm, horizon):
    """Pre-registered rule (VERIFIER_LOG, before any fault or candidate number): noise = repeated replays of the
    reference arm; a candidate FAILS if any primary statistic at the longest horizon exceeds
    noise_max + 2 * (noise_max - noise_min)."""
    h = max(x for x in HORIZONS if x <= horizon)
    noise = [r for r in rows if r["arm"] == ref_arm]
    out = dict(horizon=h, rule="cand > noise_max + 2*(noise_max - noise_min), any primary stat", lines=[])
    if len(noise) < 3:
        out["lines"].append(f"VERDICT n/a: need >=3 replays of {ref_arm}, got {len(noise)}")
        return out
    band = {}
    for k in PRIMARY:
        v = [r[f"h{h}/{k}"] for r in noise]
        band[k] = dict(min=min(v), max=max(v), limit=max(v) + 2 * (max(v) - min(v)))
    out["noise_band"] = band
    out["candidates"] = {}
    for r in rows:
        if r["arm"] == ref_arm:
            continue
        over = {k: dict(value=r[f"h{h}/{k}"], limit=band[k]["limit"],
                        ratio=r[f"h{h}/{k}"] / band[k]["limit"] if band[k]["limit"] else float("inf"))
                for k in PRIMARY if r[f"h{h}/{k}"] > band[k]["limit"]}
        worst_noise = max(n["nonfinite_envs"] for n in noise)
        if r["nonfinite_envs"] > worst_noise:
            over["nonfinite_envs"] = dict(value=r["nonfinite_envs"], limit=worst_noise, ratio=float("inf"))
        name = r["arm"] + ("" if r["step_path"] == "stock" else f"@{r['step_path']}")
        out["candidates"][name] = dict(passed=not over, exceeded=over)
        worst = max(over.items(), key=lambda kv: kv[1]["ratio"])[0] if over else None
        out["lines"].append(f"VERDICT {name}: {'PASS' if not over else 'FAIL'} "
                            f"({len(over)}/{len(PRIMARY)} stats over noise limit, nonfinite envs {r['nonfinite_envs']}"
                            + (f"; worst {worst} {over[worst]['value']:.4g} vs limit {over[worst]['limit']:.4g}" if worst else "")
                            + ")")
    return out


Z_LIMIT = 8.0


def verdict_z(rows, noise_rows, horizon, z_limit=Z_LIMIT):
    """Rule v2 (set 2026-12-26 after replay_cal2, where v1 false-alarmed on 1 of 4 stock controls):
    noise = >=8 replays of the reference arm (this process or --noise_from); a candidate FAILS if any primary
    statistic is more than z_limit noise SDs above the noise mean, or it has more nonfinite envs than any noise
    replay. Leave-one-out z of the 8 stock replays in replay_cal2 reached 5.4."""
    import statistics as st
    h = max(x for x in HORIZONS if x <= horizon)
    out = dict(horizon=h, rule=f"z > {z_limit} on any primary stat vs noise mean/SD, or extra nonfinite envs",
               n_noise=len(noise_rows), lines=[], candidates={})
    if len(noise_rows) < 5:
        out["lines"].append(f"VERDICT_Z n/a: need >=5 noise replays, got {len(noise_rows)}")
        return out
    stats = {k: (st.mean(v), st.stdev(v)) for k in PRIMARY for v in [[r[f"h{h}/{k}"] for r in noise_rows]]}
    worst_noise = max(r["nonfinite_envs"] for r in noise_rows)
    out["noise"] = {k: dict(mean=m, sd=sd) for k, (m, sd) in stats.items()}
    noise_ids = {id(r) for r in noise_rows}
    for r in rows:
        if id(r) in noise_ids:
            continue
        z = {k: (r[f"h{h}/{k}"] - m) / sd if sd > 0 else float("inf") for k, (m, sd) in stats.items()}
        z = {k: (v if v == v else float("inf")) for k, v in z.items()}  # NaN stat -> fail
        over = {k: v for k, v in z.items() if v > z_limit}
        if r["nonfinite_envs"] > worst_noise:
            over["nonfinite_envs"] = float(r["nonfinite_envs"])
        name = r["arm"] + ("" if r.get("step_path", "stock") == "stock" else f"@{r['step_path']}")
        top = max(z.items(), key=lambda kv: kv[1])
        out["candidates"][name] = dict(passed=not over, z=z, exceeded=over, nonfinite_envs=r["nonfinite_envs"])
        out["lines"].append(f"VERDICT_Z {name}: {'PASS' if not over else 'FAIL'} max z {top[1]:.1f} ({top[0]}), "
                            f"{len(over)} over limit {z_limit}, nonfinite envs {r['nonfinite_envs']}")
    return out


class Arm:
    """Install solver variant and planted fault for the duration of one replay, then restore."""

    def __init__(self, u, spec):
        self.u, self.spec = u, spec
        solver, _, fault = spec.split("~")[0].partition(":")  # "~label" names a repeat, e.g. stock~ctl1
        self.solver, self.fault = solver, fault or "none"

    def __enter__(self):
        import warp as wp
        from src.physics import installed
        b = self.u.sim.backend_manager.backend
        self.b, m, d = b, b.solver.mjw_model, b.solver.mjw_data
        self.m = m
        self.restore = []
        if self.fault == "tol10":
            tol = wp.to_torch(m.opt.tolerance)
            self.restore.append((tol, tol.clone()))
            tol.mul_(10)
        elif self.fault == "iter3":
            old = m.opt.iterations
            m.opt.iterations = 3
            self.restore.append(("iter", old))
        elif self.fault == "fric05":
            fr = wp.to_torch(m.geom_friction)
            self.restore.append((fr, fr.clone()))
            fr[..., 0].mul_(0.5)
        elif self.fault != "none":
            raise ValueError(self.fault)
        self.ctx = installed(m, d, self.solver)
        self.ctx.__enter__()
        b.invalidate_graph()
        return self

    def __exit__(self, *exc):
        self.b.invalidate_graph()
        self.ctx.__exit__(*exc)
        for target, old in self.restore:
            if target == "iter":
                self.m.opt.iterations = old
            else:
                target.copy_(old)
        self.b.invalidate_graph()


def main(a):
    from bench.steps import actor_from_checkpoint
    from tensordict import TensorDict
    t0 = time.perf_counter()
    report = dict(args={k: str(v) for k, v in vars(a).items()}, arms=[])

    def save():
        (a.out / "arms.json").write_text(json.dumps(report, indent=1) + "\n")

    with task_env(a) as env:
        u = env.unwrapped
        report["env_ready_s"] = round(time.perf_counter() - t0, 1)
        reader = Observables(u)
        H = a.horizon
        if a.ref:
            z = np.load(a.ref)
            dev = u.device
            ref_starts = {k: torch.from_numpy(z["start_" + k]).to(dev) for k in FIELDS}
            ref_traj = {k: torch.from_numpy(z["traj_" + k]).to(dev) for k in FIELDS}
            ref_actions = torch.from_numpy(z["actions"]).to(dev)
            ref_done = torch.from_numpy(z["done_at"]).to(dev)
            H = min(H, ref_actions.shape[0])
            report["reference"] = dict(source=str(a.ref), arm=str(z["arm"]))
        else:
            obs, _ = env.reset(seed=a.seed)
            actor, ckpt = actor_from_checkpoint(a.task, a.checkpoint, TensorDict(obs, batch_size=[u.num_envs]),
                                                u.action_manager.total_action_dim, u.device)
            t = time.perf_counter()
            with Arm(u, a.ref_arm):
                _, ref_actions, actor_traj, actor_done = rollout(env, reader, a.seed, H, actor=actor)
                # The reference trajectory is the open-loop replay of those actions in the reference arm,
                # recorded exactly as candidates are, so closed-loop vs open-loop never enters the score.
                ref_starts, _, ref_traj, ref_done = rollout(env, reader, a.seed, H, actions=ref_actions)
            report["actor_vs_replay"] = divergence(actor_traj, actor_done, ref_traj, ref_done, H)
            np.savez_compressed(a.out / "reference.npz", arm=a.ref_arm, actions=ref_actions.cpu().numpy(),
                                done_at=ref_done.cpu().numpy(),
                                **{"start_" + k: v.cpu().numpy() for k, v in ref_starts.items()},
                                **{"traj_" + k: v.cpu().numpy() for k, v in ref_traj.items()})
            report["reference"] = dict(arm=a.ref_arm, checkpoint=ckpt, seconds=round(time.perf_counter() - t, 1),
                                       done_within_h=int((ref_done <= H).sum()))
        save()
        for spec in a.arms:
            t = time.perf_counter()
            with Arm(u, spec):
                starts, _, traj, done = rollout(env, reader, a.seed, H, actions=ref_actions)
            start_diff = {k: float((starts[k] - ref_starts[k]).abs().max()) for k in FIELDS}
            row = dict(arm=spec, step_path=a.step_path, seconds=round(time.perf_counter() - t, 1),
                       start_max_abs_diff=start_diff, **divergence(ref_traj, ref_done, traj, done, H))
            report["arms"].append(row)
            save()
            print("ARM", spec, {k: round(row[k], 4) for k in (f"h{H}/peg_pos_mm/p90", f"h{H}/wrist_force_N/p90",
                                                              f"h{H}/wrist_torque_Nm/p90") if k in row},
                  "start_diff", max(start_diff.values()), flush=True)
    report["verdict"] = verdict(report["arms"], a.ref_arm, a.horizon)
    if a.noise_from:
        noise_rows = [r for r in json.loads(a.noise_from.read_text())["arms"] if r["arm"] == a.ref_arm]
    else:
        noise_rows = [r for r in report["arms"] if r["arm"] == a.ref_arm]
    report["verdict_z"] = verdict_z(report["arms"], noise_rows, a.horizon)
    report["verdict"]["lines"] += report["verdict_z"]["lines"]
    report["total_s"] = round(time.perf_counter() - t0, 1)
    save()
    for line in report["verdict"]["lines"]:
        print(line, flush=True)
    print("REPLAY_DONE total_s", report["total_s"], flush=True)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--ref", type=Path, default=None, help="reference.npz from any backend; else recorded here")
    p.add_argument("--ref_arm", default="stock")
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--noise_from", type=Path, default=None,
                   help="arms.json whose reference-arm replays (same --ref) are the noise, e.g. for --step_path runs")
    p.add_argument("--step_path", default="stock")
    p.add_argument("--checkpoint", type=Path, default=os.environ.get("FASTPATH_CHECKPOINT"),
                   help="trained actor checkpoint (default: $FASTPATH_CHECKPOINT)")
    args = p.parse_args()
    # task_env changes into --out, so input paths must be absolute
    if args.checkpoint is None:
        p.error("--checkpoint or $FASTPATH_CHECKPOINT is required")
    args.checkpoint = Path(args.checkpoint).resolve(strict=True)
    args.ref = args.ref.resolve(strict=True) if args.ref else None
    args.noise_from = args.noise_from.resolve(strict=True) if args.noise_from else None
    if args.step_path != "stock":
        from src.step import step_path
        with step_path(args.step_path):
            main(args)
    else:
        main(args)
