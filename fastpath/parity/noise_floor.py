"""Compare independent recordings. All reductions retain full precision; image values use native levels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def stats(diff):
    a = np.asarray(diff).reshape(-1)
    if not a.size:
        return dict(n=0, max_abs=None, p99_abs=None, mean_abs=None)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite difference")
    return dict(n=int(a.size), max_abs=float(a.max()), p99_abs=float(np.percentile(a, 99)), mean_abs=float(a.mean()))


def absolute(a, b):
    if a.shape != b.shape:
        raise ValueError(f"incompatible array shapes {a.shape} and {b.shape}")
    return np.abs(a.astype(np.float64) - b.astype(np.float64))


def summarize(dst, key, a, b, steps=None, relative=False):
    diff = absolute(np.asarray(a), np.asarray(b))
    row = stats(diff)
    if steps is not None:
        if len(steps) != len(a):
            raise ValueError(f"{key}: {len(steps)} step labels for {len(a)} records")
        row["per_step"] = {str(t): stats(d) for t, d in zip(steps, diff)}
    if relative:
        # Symmetric relative error, zero when both references are zero.
        scale = np.maximum(np.abs(a), np.abs(b))
        rel = np.divide(diff, scale, out=np.zeros_like(diff), where=scale != 0)
        row["relative"] = stats(rel)
    dst[key] = row


def group_contacts(worlds, geoms):
    groups = defaultdict(list)
    for i, (world, (g1, g2)) in enumerate(zip(worlds, geoms)):
        groups[int(world), int(min(g1, g2)), int(max(g1, g2))].append(i)
    return groups


def wrench_at_reference(positions, wrenches, reference):
    """Sum point wrenches about one common reference, including the moment of each force."""
    force = wrenches[:, :3]
    torque = wrenches[:, 3:] + np.cross(positions - reference, force)
    return np.concatenate((force.sum(axis=0), torque.sum(axis=0)))


def contacts(dst, a, b, nenv, frame_steps):
    """Unordered geom pairs. Within pairs match points to minimise total world-space distance."""
    arrays = [[z["contact_" + k] for k in ("offsets", "worldid", "geom", "pos", "wrench_w")] for z in (a, b)]
    points, wrenches, net, same_sets, jaccard, unmatched = [], [], [], [], [], []
    for t in range(len(arrays[0][0]) - 1):
        frames = []
        for offsets, worlds, geom, pos, wrench in arrays:
            subset = slice(offsets[t], offsets[t + 1])
            gids = geom[subset]
            # Orient every wrench to the same geom ordering before computing differences.
            signs = np.where(gids[:, 0] <= gids[:, 1], 1, -1)[:, None]
            frames.append((group_contacts(worlds[subset], gids), pos[subset], wrench[subset] * signs))
        (ag, ap, aw), (bg, bp, bw) = frames
        sets_a, sets_b = [set() for _ in range(nenv)], [set() for _ in range(nenv)]
        for world, g1, g2 in ag:
            sets_a[world].add((g1, g2))
        for world, g1, g2 in bg:
            sets_b[world].add((g1, g2))
        same_sets.append([x == y for x, y in zip(sets_a, sets_b)])
        jaccard.append([len(x & y) / len(x | y) if x | y else 1.0 for x, y in zip(sets_a, sets_b)])
        frame_p, frame_w, frame_net, missed = [], [], [], 0
        for key in sorted(ag.keys() | bg.keys()):
            ia, ib = ag.get(key, []), bg.get(key, [])
            # Symmetric reference near the contacting bodies, independent of the scene's grid origin.
            reference = np.concatenate((ap[ia], bp[ib])).mean(axis=0, dtype=np.float64)
            net_a = wrench_at_reference(ap[ia], aw[ia], reference)
            net_b = wrench_at_reference(bp[ib], bw[ib], reference)
            frame_net.append(absolute(net_a, net_b))
            missed += abs(len(ia) - len(ib))
            if ia and ib:
                i, j = linear_sum_assignment(cdist(ap[ia], bp[ib]))
                ia, ib = np.asarray(ia)[i], np.asarray(ib)[j]
                frame_p.append(absolute(ap[ia], bp[ib]))
                frame_w.append(absolute(aw[ia], bw[ib]))
        points.append(np.concatenate(frame_p) if frame_p else np.empty((0, 3)))
        wrenches.append(np.concatenate(frame_w) if frame_w else np.empty((0, 6)))
        net.append(np.asarray(frame_net).reshape(-1, 6))
        unmatched.append(missed)
    for key, seq in [("contact_pos_matched", points), ("contact_wrench_matched", wrenches),
                     ("contact_force_matched_N", [w[:, :3] for w in wrenches]),
                     ("contact_torque_matched_Nm", [w[:, 3:] for w in wrenches]),
                     ("contact_pair_net_wrench_union", net),
                     ("contact_pair_net_force_N", [w[:, :3] for w in net]),
                     ("contact_pair_net_torque_Nm", [w[:, 3:] for w in net])]:
        dst[key] = stats(np.concatenate(seq))
        dst[key]["per_step"] = {str(t): stats(d) for t, d in zip(frame_steps, seq)}
    counts_equal = a["contact_count"] == b["contact_count"]
    return dict(net_torque_reference="Centroid of the pooled A and B contact positions for this world and geom pair.",
                count_agreement=float(np.mean(counts_equal)), pair_set_agreement=float(np.mean(same_sets)),
                mean_world_pair_jaccard=float(np.mean(jaccard)), unmatched_points=sum(unmatched),
                per_step=[dict(step=frame_steps[i], count_agreement=float(counts_equal[i].mean()),
                               pair_set_agreement=float(np.mean(s)), mean_world_pair_jaccard=float(np.mean(j)),
                               unmatched_points=missed)
                          for i, (s, j, missed) in enumerate(zip(same_sets, jaccard, unmatched))])


def compare_constants(first, second):
    """Hash identical arrays before decompressing; report numeric changes separately from process-local handles."""
    left, right = [json.loads((p / "constants.json").read_text()) for p in (first, second)]
    result = dict(identical_arrays=0, identical_scalars=0, changed={}, handle_or_struct={}, scalar_changes={})
    with np.load(first / "constants.npz") as a, np.load(second / "constants.npz") as b:
        common = left["arrays"].keys() & right["arrays"].keys()
        result["unpaired_arrays"] = sorted(left["arrays"].keys() ^ right["arrays"].keys())
        for k in sorted(common):
            x, y = left["arrays"][k], right["arrays"][k]
            if x["sha256"] == y["sha256"] and x["dtype"] == y["dtype"] and x["shape"] == y["shape"]:
                result["identical_arrays"] += 1
                continue
            if x["shape"] != y["shape"] or x["dtype"] != y["dtype"]:
                result["changed"][k] = dict(A_shape=x["shape"], B_shape=y["shape"],
                                            A_dtype=x["dtype"], B_dtype=y["dtype"])
                continue
            xa, ya = a[x["array"]], b[y["array"]]
            if xa.dtype.kind not in "ufib" or any(word in k.lower() for word in ("ptr", "handle")):
                result["handle_or_struct"][k] = dict(dtype=x["dtype"], shape=x["shape"],
                                                      unequal=int(np.count_nonzero(xa != ya)))
            else:
                delta = absolute(xa, ya)
                finite = np.isfinite(delta)
                result["changed"][k] = stats(delta[finite])
                result["changed"][k]["nonfinite_difference_count"] = int((~finite).sum())
    result["unpaired_scalars"] = sorted(left["scalars"].keys() ^ right["scalars"].keys())
    for k in sorted(left["scalars"].keys() & right["scalars"].keys()):
        x, y = left["scalars"][k], right["scalars"][k]
        if x == y:
            result["identical_scalars"] += 1
        else:
            result["scalar_changes"][k] = dict(A=x, B=y)
    return result


def first_episode_errors(a, b, steps):
    """Separate accumulated trajectory error from differences introduced by automatic bank resampling."""
    finished = a["terminated"] | a["truncated"] | b["terminated"] | b["truncated"]
    active = ~np.logical_or.accumulate(finished, axis=0)
    rows = {str(t): {"worlds": int(mask.sum())} for t, mask in zip(steps, active)}
    for key in ("joint_pos", "joint_vel", "peg_pos_w", "wrist_force", "wrist_torque"):
        diff = absolute(a[key], b[key])
        for t, mask, values in zip(steps, active, diff):
            rows[str(t)][key] = stats(values[mask])
    return rows


def tensor_leaves(value, name):
    import torch
    if isinstance(value, torch.Tensor):
        yield name, value.detach().double().numpy()
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from tensor_leaves(v, f"{name}/{k}")
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            yield from tensor_leaves(v, f"{name}/{i}")


def ppo_comparison(out, first, second, replay):
    import torch
    metrics = {}
    outputs = [json.loads((p / "ppo.json").read_text()) for p in (first, second)]

    def updates(a, b, prefix):
        for key in ("losses", "grad_norm"):
            for kind in a[key]:
                x, y = np.asarray(a[key][kind]), np.asarray(b[key][kind])
                summarize(metrics, f"{prefix}/{key}/{kind}", x, y, relative=True)
    updates(*outputs, "independent")
    if replay:
        updates(outputs[0], json.loads((replay / "ppo.json").read_text()), "same_batch")
    bundles = [torch.load(p / "ppo.pt", weights_only=False, map_location="cpu") for p in (first, second)]
    for bundle in bundles:
        if "pointcloud_archive" in bundle:
            from reference.pointcloud_archive import decode
            bundle["storage"]["observations"]["pointcloud"] = decode(bundle.pop("pointcloud_archive"))
    xs, ys = [dict(tensor_leaves(z, "bundle")) for z in bundles]
    if xs.keys() != ys.keys():
        raise ValueError("different replay-bundle tensor keys")
    for key in xs:
        a, b = xs[key], ys[key]
        steps = list(range(1, len(a) + 1)) if key.startswith("bundle/storage/") and a.ndim else None
        summarize(metrics, key, a, b, steps)
    out["ppo"] = metrics
    return outputs


def table(metrics):
    rows = ["| Quantity | Max abs | P99 abs | Mean abs |", "|---|---:|---:|---:|"]
    for key, value in metrics.items():
        cells = ["—" if value[k] is None else f"{value[k]:.7g}" for k in ("max_abs", "p99_abs", "mean_abs")]
        rows.append("| " + " | ".join([key, *cells]) + " |")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ppo-first", type=Path)
    p.add_argument("--ppo-second", type=Path)
    p.add_argument("--ppo-replay", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a_meta, b_meta = [json.loads((p / "result.json").read_text()) for p in (args.first, args.second)]
    for key in ("env_count", "bank_sha256", "steps", "env_seed", "action_seed", "task", "image_steps", "image_envs",
                "contact_steps", "frame_steps"):
        if a_meta[key] != b_meta[key]:
            raise ValueError(f"recordings disagree on {key}")
    out = dict(env_count=a_meta["env_count"], refs=[str(args.first), str(args.second)],
               same_gpu=a_meta["gpu_end"]["uuid"] == b_meta["gpu_end"]["uuid"],
               gpu=[a_meta["gpu_end"], b_meta["gpu_end"]], metrics={})
    metrics = out["metrics"]
    with np.load(args.first / "rollout.npz") as a, np.load(args.second / "rollout.npz") as b:
        if set(a) != set(b):
            raise ValueError("recording schemas differ")
        for key in a:
            if key.startswith("contact_") and key != "contact_count":
                continue
            x, y = a[key], b[key]
            steps = a_meta["image_steps"] if key.endswith("_rgb") or key == "dino" else a_meta["frame_steps"]
            summarize(metrics, key, x, y, [0] if key.startswith("start_") else steps)
            if key == "dino":
                x, y = x.astype(np.float64), y.astype(np.float64)
                nx, ny = np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1)
                similarity = np.divide((x * y).sum(-1), nx * ny, out=np.zeros_like(nx), where=nx * ny != 0)
                similarity[np.all(x == y, axis=-1)] = 1
                summarize(metrics, "dino_cosine_distance", np.clip(similarity, -1, 1),
                          np.ones_like(similarity), steps)
        out["contacts"] = contacts(metrics, a, b, a_meta["env_count"], a_meta["contact_steps"])
        start_keys = ["start_bank_slot", "start_joint_pos", "start_joint_vel", "start_peg_pos_w", "start_peg_quat_xyzw",
                      "start_peg_lin_vel_w", "start_peg_ang_vel_w"]
        if a_meta["steps"]:
            # Includes fixed workpiece and robot root poses in the task's bank-packing order.
            start_keys.append("start_reset_state")
            out["first_episode_per_step"] = first_episode_errors(a, b, a_meta["frame_steps"])
        out["identical_starts"] = all(metrics[key]["max_abs"] == 0 for key in start_keys)
        out["identical_actions"] = metrics["action"]["max_abs"] == 0 if a_meta["steps"] else None
        out["identical_start_and_actions"] = out["identical_starts"] and out["identical_actions"] is not False
    out["constants"] = compare_constants(args.first, args.second)
    if bool(args.ppo_first) != bool(args.ppo_second):
        p.error("pass both --ppo-first and --ppo-second")
    if args.ppo_first:
        ppo_comparison(out, args.ppo_first, args.ppo_second, args.ppo_replay)
    verdict = "PASS" if out["identical_start_and_actions"] else "FAIL"
    scope = "fixed bank starts (reset only, zero actions or solved steps)" if not a_meta["steps"] else "fixed bank starts and actions"
    hardware = "on the same GPU" if out["same_gpu"] else "across two GPUs"
    report = [f"{verdict} {scope} across {a_meta['env_count']} worlds {hardware}.",
              "Raw units throughout. Contact wrenches on matched points use nearest-position assignment within each world and geom pair.",
              "", *table(metrics), "",
              f"Contact counts agree in {out['contacts']['count_agreement']:.4%} of step/worlds. "
              f"Pair sets agree in {out['contacts']['pair_set_agreement']:.4%}.",
              "Per-step growth and unmatched-contact counts are in result.json."]
    if "ppo" in out:
        report.extend(["", "### Stock PPO", "", *table(out["ppo"]),
                       "", "Relative errors use max(abs(A),abs(B)) as the denominator. Both zero gives zero."])
        for key, row in out["ppo"].items():
            if "relative" in row:
                report.append(f"- {key} max relative error {row['relative']['max_abs']:.7g}")
    # Global and per-step numbers from the same run are the empirical floor for later rounds.
    (args.out / "result.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    (args.out / "table.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    return int(verdict == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
