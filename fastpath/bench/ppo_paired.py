"""Reset and compare two update implementations on one resident production rollout."""
import argparse
import json
import os
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace
from unittest.mock import patch

import torch
from scipy.stats import t

from common import gpu_state
from ppo_prod import OUT, measure, occupancy_guard, replay, reset, write_json
from parity.ppo_gate import compare
from src.ppo.packed import variant


@contextmanager
def update_variant(alg, name):
    """Precision-changing diagnostic arms stay in the benchmark."""
    if name == "tf32":
        original = torch.get_float32_matmul_precision()
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            yield
        finally:
            torch.set_float32_matmul_precision(original)
    elif name == "bf16-actor":
        actor = alg._raw_actor
        def autocast_call(fn, output_float):
            def call(*args, **kwargs):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = fn(*args, **kwargs)
                return result.float() if output_float else result
            return call
        # Limit each autocast weight cache to one call. The action distribution,
        # PPO arithmetic, critic and optimizer remain on the stock FP32 path.
        with ExitStack() as stack:
            for obj, method, output_float in ((actor, "get_latent", False), (actor.mlp, "forward", True),
                                               (actor, "predict_return", True)):
                stack.enter_context(patch.object(obj, method, autocast_call(getattr(obj, method), output_float)))
            yield
    else:
        with variant(alg, name):
            yield


def interval(values):
    average, sd = mean(values), stdev(values)
    half = float(t.ppf(.975, len(values) - 1)) * sd / len(values) ** .5
    return dict(mean=average, sd=sd, ci=[average-half, average+half], half_width=half)


def summarize(rows):
    deltas, percentages, stock, fast = [], [], [], []
    for block in sorted({r["block"] for r in rows if r["block"] >= 0}):
        times = [[r["ms"]["total"] for r in rows if r["block"] == block and r["arm"] == arm]
                 for arm in ("stock", "fast")]
        assert all(len(group) == 2 for group in times)
        a, b = map(mean, times)
        stock.append(a)
        fast.append(b)
        deltas.append(b-a)
        percentages.append(100*(b-a)/a)
    ms, pct = interval(deltas), interval(percentages)
    return dict(stock_ms=mean(stock), fast_ms=mean(fast), differences_ms=deltas, percentages=percentages,
                ms=ms, pct=pct, faster_blocks=sum(d < 0 for d in deltas), blocks=len(deltas),
                timing_pass=ms["ci"][1] < 0 and pct["mean"] <= -2)


def timing(alg, initial, manifest, args, check):
    from torch._dynamo.utils import counters
    rows = []
    # Block -1 gives each arm two warmups, including lazy compilation if any.
    baseline = {}
    for block in range(-1, args.blocks):
        order = ("stock", "fast", "fast", "stock") if block % 2 == 0 else ("fast", "stock", "stock", "fast")
        for arm in order:
            check()
            reset(alg, initial, manifest, args.permutation_seed)
            graphs = counters["stats"]["unique_graphs"]
            with update_variant(alg, args.variant) if arm == "fast" else nullcontext():
                row = measure(alg, args.device)
            new_graphs = counters["stats"]["unique_graphs"] - graphs
            assert block < 0 or new_graphs == 0, "compilation in a timed update"
            row.update(block=block, arm=arm, gpu=gpu_state(args.device), new_graphs=new_graphs)
            check()
            values = row["losses"], row["stats"]
            assert baseline.setdefault(arm, values) == values
            if args.variant == "unbind" and len(baseline) == 2:
                assert baseline["stock"] == baseline["fast"]
            rows.append(row)
        print(f"finished block {block}", flush=True)
    return dict(rows=rows, summary=summarize(rows))


def gate(alg, initial, manifest, args, check):
    from ppo_evidence import gate_sample
    results = {}
    for seed in args.seeds:
        for label in ("stock", "floor", "fast"):
            check()
            run = SimpleNamespace(**vars(args))
            run.out = args.out / f"{label}-{seed}"
            run.out.mkdir(parents=True, exist_ok=True)
            run.permutation_seed = seed
            reset(alg, initial, manifest, seed)
            with update_variant(alg, args.variant) if label == "fast" else nullcontext():
                row = gate_sample(alg, run, initial, manifest)
            row["gpu_before"] = gpu_state(args.device)
            write_json(run.out / "result.json", row)
            if label != "stock":
                result = compare(args.out / f"stock-{seed}", run.out, initial["initial"])
                results[f"{label}-{seed}"] = result
                print(f'{label}-{seed} passed={result["passed"]} exact={result["exact"]}', flush=True)
    return dict(comparisons=results, passed=all(r["exact"] if k.startswith("floor") or args.variant == "unbind"
                                                else r["passed"] for k, r in results.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--uuid", default="GPU-89df7924-6b0e-f2d1-b84b-28df43b483af")
    parser.add_argument("--batch", type=Path, default=OUT / "batch")
    parser.add_argument("--mode", choices=["timing", "gate"], required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    if args.blocks < 10 or os.getenv("FASTPATH_PPO_MB") not in ("4", "8"):
        parser.error("require >=10 blocks and FASTPATH_PPO_MB=4 or 8")
    args.fast, args.permutation_seed = False, None
    args.out.mkdir(parents=True, exist_ok=True)
    before = gpu_state(args.device)
    if before["uuid"] != args.uuid:
        print(f'Claimed {before["uuid"]}, require {args.uuid}', flush=True)
        raise SystemExit(75)
    torch.cuda.set_device(args.device)
    with occupancy_guard(args) as (samples, check):
        alg, initial, manifest = replay(args)
        operation = timing if args.mode == "timing" else gate
        result = operation(alg, initial, manifest, args, check)
    result.update(occupancy=samples, gpu_before=before, minibatches=alg.num_mini_batches, variant=args.variant)
    write_json(args.out / "result.json", result)
    print(json.dumps(result.get("summary", result.get("passed"))), flush=True)
    raise SystemExit(0 if result.get("passed", True) else 1)


if __name__ == "__main__":
    main()
