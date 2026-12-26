"""Apply the registered round-five judge to completed, accepted rollout directories."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
import os
from math import comb, prod
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t


METRICS = (
    "success",
    *(f"{field}_p{p}" for field in ("force", "torque", "position", "orientation")
      for p in (50, 90, 99)),
    "length_mean",
)
UNITS = {
    "success": "worlds", "force": "N", "torque": "N m", "position": "m",
    "orientation": "rad", "length": "policy steps",
}
START_FIELDS = ("bank_slot", "reset_state", "qpos", "qvel", "qacc_warmstart", "ctrl")
CHECKPOINT = "0defe53df2e0b7357845eebed4532c99bd08af462332611c1eb68593b466ac03"
CARD = os.environ.get("JUDGE_CARD_UUID", "GPU-c3291ef6-194f-bc7d-6f93-5810a5b4497f")
RNG_SEED = 20261226
BOOTSTRAPS = 20_000
MONTE_CARLO = 200_000


def holm(p):
    """Return Holm's familywise adjusted p-values in the original metric order."""
    p = np.asarray(p, dtype=float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid p-value")
    order = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def permutation(groups, rng, exact_limit=1_000_000, random_draws=MONTE_CARLO):
    """Two-sided, within-seed relabeling of whole launches, jointly for all columns."""
    nstock = sum(len(stock) for stock, _ in groups)
    narm = sum(len(arm) for _, arm in groups)
    scale = 1 / narm + 1 / nstock
    strata = []
    observed_sum = 0.
    for stock, arm in groups:
        x = np.concatenate((stock, arm)).astype(float)
        # Subtract a fixed origin first so constant columns have exactly zero range.
        x -= x[0].copy()
        x -= x.mean(axis=0)
        strata.append((x, len(arm)))
        observed_sum = observed_sum + x[len(stock):].sum(axis=0)
    assignments = prod(comb(len(x), k) for x, k in strata)
    # In centered coordinates T is scale times the sum over candidate observations.
    # Summation order can differ between mathematically tied assignments.
    bound = sum(np.abs(x).sum(axis=0) for x, _ in strata)
    threshold = np.abs(observed_sum) - 32 * np.finfo(float).eps * bound
    counts = np.zeros_like(observed_sum, dtype=np.int64)
    exact = assignments <= exact_limit
    draws = assignments if exact else random_draws
    if exact:
        tables = []
        for x, k in strata:
            sums = np.array([x[list(idx)].sum(axis=0) for idx in combinations(range(len(x)), k)])
            tables.append(sums)
    for begin in range(0, draws, 4096):
        size = min(4096, draws - begin)
        batch = np.zeros((size, len(counts)))
        if exact:
            # Mixed-radix indexing enumerates each cross-seed assignment once.
            indices = np.arange(begin, begin + size)
            for table in tables:
                batch += table[indices % len(table)]
                indices //= len(table)
        else:
            for x, k in strata:
                template = np.broadcast_to(np.arange(len(x)) < k, (size, len(x)))
                labels = rng.permuted(template, axis=1)
                batch += np.einsum("ij,jk->ik", labels, x)
        counts += (np.abs(batch) >= threshold).sum(axis=0)
    p = counts / draws if exact else (counts + 1) / (draws + 1)
    return observed_sum * scale, p, dict(exact=exact, assignments=assignments, draws=draws)


def compare(stock_by_seed, arm_by_seed):
    seeds = sorted(stock_by_seed)
    groups = [(stock_by_seed[s], arm_by_seed[s]) for s in seeds]
    rng = np.random.default_rng(RNG_SEED)
    delta, p, method = permutation(groups, rng)
    corrected = holm(p)
    sizes = [(len(stock), len(arm)) for stock, arm in groups]
    total_stock, total_arm = np.sum(sizes, axis=0)
    # Re-centering each bootstrap resample is equivalent to this weighted sum of
    # within-seed differences, including for unequal arm fractions across seeds.
    weights = [a * b / (a + b) * (1 / total_stock + 1 / total_arm) for a, b in sizes]
    within_var = sum((len(s) - 1) * s.var(axis=0, ddof=1) for s, _ in groups)
    pooled_sd = np.sqrt(within_var / (total_stock - len(groups)))
    se = pooled_sd * np.sqrt(sum(w**2 * (1/a + 1/b) for w, (a, b) in zip(weights, sizes)))
    # Approximate 80%-power detectable common shift using the strictest Holm alpha.
    # The centering estimator attenuates a common shift by sum(weights) if nonbalanced.
    df = total_stock - len(groups)
    critical = t.isf(.05 / (2 * len(p)), df)

    def power_error(shift_in_se):
        return nct.sf(critical, df, -shift_in_se) + nct.sf(critical, df, shift_in_se) - .80

    mde = brentq(power_error, 0, 2 * critical + 10) * se / sum(weights)
    boot = np.zeros((BOOTSTRAPS, len(delta)))
    seed_deltas = []
    for weight, (stock, arm) in zip(weights, groups):
        seed_deltas.append(arm.mean(axis=0) - stock.mean(axis=0))
        for sign, rows in ((1, arm), (-1, stock)):
            for offset in range(0, BOOTSTRAPS, 1024):
                target = boot[offset:offset + 1024]
                indices = rng.integers(len(rows), size=(len(target), len(rows)))
                target += sign * weight * rows[indices].mean(axis=1)
    intervals = np.percentile(boot, [2.5, 97.5], axis=0)
    rows = {}
    for i, name in enumerate(METRICS):
        shifts = {s: float(d[i]) for s, d in zip(seeds, seed_deltas)}
        same_sign = all(x > 0 for x in shifts.values()) or all(x < 0 for x in shifts.values())
        stock_range = {}
        for s, (stock, _) in zip(seeds, groups):
            column = stock[:, i]
            stock_range[s] = dict(min=float(column.min()), max=float(column.max()),
                                  sd=float(column.std(ddof=1)))
        rows[name] = dict(
            unit=UNITS[name.split("_")[0]], delta=float(delta[i]), ci95=intervals[:, i].tolist(), raw_p=float(p[i]),
            holm_p=float(corrected[i]), significant=bool(corrected[i] <= .05),
            stock=stock_range, pooled_stock_sd=float(pooled_sd[i]),
            standardized=float(delta[i]/pooled_sd[i]) if pooled_sd[i] else None,
            same_nonzero_sign=same_sign, by_seed_delta=shifts, mde80=float(mde[i]),
        )
    return dict(permutation=method, statistics=rows,
                significant=[name for name, row in rows.items() if row["significant"]])


def accepted_paths(folder, candidate, controls):
    groups = {}
    for seed_dir in sorted(folder.glob("seed_*")):
        if not seed_dir.is_dir() or not seed_dir.name[5:].isdigit():
            continue
        seed = int(seed_dir.name[5:])
        groups[seed] = {}
        for arm in ("stock", candidate, *controls):
            paths = sorted((p for p in seed_dir.glob(arm + "_*")
                            if p.is_dir() and p.name[len(arm)+1:].isdigit()),
                           key=lambda p: int(p.name[len(arm)+1:]))
            minimum = 3 if arm in controls else 5
            if len(paths) < minimum:
                raise ValueError(f"{seed_dir}: need >= {minimum} {arm} arms, found {len(paths)}")
            for path in paths:
                for key in ("result.json", "starts.npz", "episodes.npz"):
                    if not (path / key).is_file():
                        raise ValueError(f"Incomplete rollout: {path / key}")
            groups[seed][arm] = paths
    if len(groups) < 2 or 42 not in groups:
        raise ValueError("Need at least two seeds including 42")
    return groups


def start_signature(path):
    with np.load(path / "starts.npz") as arrays:
        result = {}
        for key in START_FIELDS:
            a = arrays[key]
            if a.shape[0] != 2048:
                raise ValueError(f"Invalid start shape: {path}/{key} {a.shape}")
            result[key] = (a.shape, a.dtype.str, sha256(a.tobytes()).hexdigest())
    return result


def read_health(path, meta):
    health = {k: meta["physics_counts"][k] for k in ("blowup_envs", "sanitized_envs")}
    health.update({k: meta[k] for k in ("nonfinite_state", "nonfinite_wrench", "nonfinite_io")})
    if "nonfinite_dof_substeps" in meta:
        health["nonfinite_dof_substeps"] = meta["nonfinite_dof_substeps"]
    else:
        with (path.parent / (path.name + ".log")).open() as log:
            entries = [json.loads(line.split(" ", 1)[1]) for line in log
                       if line.startswith("FIXED_PHYSICS_HEALTH ")]
        if not entries or entries[-1]["policy_step"] != 300:
            raise ValueError(f"Missing final FIXED_PHYSICS_HEALTH: {path}")
        final = entries[-1]
        health["nonfinite_dof_substeps"] = dict(zip(
            final["stats_order"], final["substep_velocity_stats"], strict=True
        ))["nonfinite_dof_substeps"]
    if any(v < 0 or not np.isfinite(v) or int(v) != v for v in health.values()):
        raise ValueError(f"Invalid health counters: {path}")
    return {k: int(v) for k, v in health.items()}


def summarize_episodes(path, meta):
    with np.load(path / "episodes.npz") as z:
        ends, success, errors = z["ends"], z["success"], z["errors"]
        if (ends.shape != (2048,) or success.shape != ends.shape or errors.shape != (2048, 3)
                or np.any((ends < 0) | (ends > 300)) or not np.isin(success, [0, 1]).all()):
            raise ValueError(f"Invalid episode array: {path}")
        finished = ends != 0
        if meta["censored"] != (~finished).sum() or meta["success"] != success.sum():
            raise ValueError(f"Inconsistent episode metadata: {path}")
        lengths = np.where(finished, ends, 300)
        mask = np.arange(1, 301)[:, None] <= lengths
        xy, z_depth, orient = errors[finished].T
        quantities = {}
        for field in ("force", "torque"):
            x = z[field]
            if x.shape != mask.shape:
                raise ValueError(f"Unexpected {field} shape: {path}")
            quantities[field] = x[mask]
        quantities.update(position=np.hypot(xy, z_depth), orientation=orient)
        stats = [int(success.sum())]
        for field, x in quantities.items():
            finite = x[np.isfinite(x)].astype(float)
            stats.extend(np.percentile(finite, [50, 90, 99]).tolist() if finite.size else [None] * 3)
        stats.append(float(lengths.mean()))
    return stats


def host_record(path):
    """Check the host's accepted attempt, using physical UUIDs outside Apptainer."""
    record = json.loads(path.with_suffix(".accepted.json").read_text())
    if record["uuid"] != CARD or record["rc"] != 0:
        raise ValueError(f"Invalid accepted GPU or exit code: {path}")
    telemetry = path.parent / record["telemetry"]
    with telemetry.open() as f:
        samples = [json.loads(line) for line in f]
    pre = [r for r in samples if r["stage"] == "before"]
    active = [r for r in samples if r["stage"] in ("during", "after")]
    owners = {r["launcher_pid"] for r in active}
    if (not pre or pre[-1]["apps"] or not active or active[-1]["stage"] != "after"
            or any(r["uuid"] != CARD for r in samples)
            or any(r["foreign"] for r in active) or len(owners) != 1
            or not any(r["stage"] == "during" and r["own"] for r in active)):
        raise ValueError(f"Incomplete or contaminated host telemetry: {telemetry}")
    return dict(launcher_pid=owners.pop(), uuid=record["uuid"], telemetry=str(telemetry.resolve()),
                seconds=record["seconds"])


def load_rollouts(paths, controls):
    values, evidence, signatures, pids = {}, {}, {}, set()
    for seed, arms in paths.items():
        reference = start_signature(arms["stock"][0])
        signatures[seed] = reference
        for arm, arm_paths in arms.items():
            rows = []
            for path in arm_paths:
                if start_signature(path) != reference:
                    raise ValueError(f"Different reset bytes within seed {seed}: {path}")
                meta = json.loads((path / "result.json").read_text())
                host = host_record(path)
                solver = "stock" if arm in controls else arm
                perturb = arm if arm in controls else "none"
                if (meta["arm"] != solver or (meta.get("perturb") or "none") != perturb
                        or meta["seed"] != seed or host["launcher_pid"] in pids
                        or meta["task"] != "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-v0"
                        or not meta["checkpoint"]["strict_actor_load"]
                        or meta["checkpoint"]["sha256"] != CHECKPOINT):
                    raise ValueError(f"Invalid solver, calibration, seed, card, PID or checkpoint: {path}")
                pids.add(host["launcher_pid"])
                stats = summarize_episodes(path, meta)
                rows.append(stats)
                evidence[str(path.resolve())] = dict(seed=seed, arm=arm, pid=meta["pid"],
                    **host, container_smi_uuid=meta["gpu"]["uuid"], censored=meta["censored"], health=read_health(path, meta),
                    statistics=dict(zip(METRICS, stats, strict=True)))
            values.setdefault(arm, {})[seed] = np.array(rows, dtype=float)
    for key in ("bank_slot", "reset_state"):
        if any(signatures[s][key] == signatures[42][key] for s in signatures if s != 42):
            raise ValueError(f"Second seed must differ from seed 42 on {key}")
    return values, evidence, signatures


def judge(folder, candidate, controls):
    paths = accepted_paths(folder, candidate, controls)
    values, evidence, starts = load_rollouts(paths, controls)
    bad_health = [path for path, r in evidence.items()
                  if r["arm"] == candidate and any(r["health"].values())]
    missing = {path: [k for k, v in r["statistics"].items() if v is None]
               for path, r in evidence.items() if None in r["statistics"].values()}
    if missing:
        return dict(status="FAIL" if bad_health else "INCONCLUSIVE", candidate=candidate,
                    error="At least one registered statistic has no finite observations.",
                    missing=missing, candidate_health_failures=bad_health, rollouts=evidence)
    stock = values["stock"]
    comparisons = {arm: compare(stock, values[arm]) for arm in (candidate, *controls)}
    comparisons["placebo"] = compare({s: x[::2] for s, x in stock.items()},
                                     {s: x[1::2] for s, x in stock.items()})
    sensitive = bool(comparisons[controls[0]]["significant"]) if controls else None
    if bad_health or comparisons[candidate]["significant"]:
        status = "FAIL"
    elif controls and not sensitive:
        status = "INCONCLUSIVE"
    else:
        status = "PASS"
    orientation = comparisons[candidate]["statistics"]["orientation_p99"]
    low, high = orientation["ci95"]
    trace = orientation["significant"] or (orientation["same_nonzero_sign"] and (low > 0 or high < 0))
    return dict(status=status, candidate=candidate, primary_control=controls[0] if controls else None,
                sensitive=sensitive, candidate_health_failures=bad_health, orientation_trace=trace,
                comparisons=comparisons, rollouts=evidence, starts=starts,
                bootstrap_draws=BOOTSTRAPS, rng_seed=RNG_SEED,
                placebo="Within seed: odd-numbered entries of sorted stock pool as reference, even as pseudo-candidate.",
                mde_method="Approximate common shift for 80% power under normal equal-variance rollout noise. Two-sided noncentral t at first Holm cutoff 0.05/14 using pooled within-seed stock SD and its degrees of freedom. Permutation power also depends on the distribution.")


def print_table(result):
    for arm, comp in result["comparisons"].items():
        print(f"\n{arm} | assignments {comp['permutation']}")
        print("statistic | stock per seed min/max/SD | delta [bootstrap 95%] | p | Holm p | delta/SD | seed deltas | MDE80")
        for name, row in comp["statistics"].items():
            spreads = " ".join(f"{s}={v['min']:.5g}/{v['max']:.5g}/{v['sd']:.5g}"
                               for s, v in row["stock"].items())
            effect = row["standardized"]
            shifts = " ".join(f"{s}={d:+.5g}" for s, d in row["by_seed_delta"].items())
            lo, hi = row["ci95"]
            print(f"{name} ({row['unit']}) | {spreads} | {row['delta']:+.6g} [{lo:+.6g}, {hi:+.6g}] | "
                  f"{row['raw_p']:.6g} | {row['holm_p']:.6g} | "
                  f"{effect if effect is not None else 'undefined'} | {shifts} (agree={row['same_nonzero_sign']}) | {row['mde80']:.5g}")
    print(f"\n{result['status']} {result['candidate']}, significant "
          f"{result['comparisons'][result['candidate']]['significant']}, "
          f"positive control {result['primary_control']} significant "
          f"{result['comparisons'].get(result['primary_control'], {}).get('significant')}, "
          f"candidate health failures {len(result['candidate_health_failures'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--candidate", choices=("fast", "world"), required=True)
    parser.add_argument("--controls", nargs="*", choices=("tol10", "iter3"), default=["tol10"],
                        help="First predesignated control gates sensitivity; others are reported separately.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        result = judge(args.directory, args.candidate, args.controls)
    except (ValueError, OSError, KeyError) as error:
        result = dict(status="INCONCLUSIVE", error=str(error))
        print("INCONCLUSIVE", error)
    else:
        if "error" in result:
            print(result["status"], result["error"], result["missing"])
        else:
            print_table(result)
    dst = args.out or args.directory / f"power_{args.candidate}.json"
    dst.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
