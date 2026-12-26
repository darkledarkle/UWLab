"""Drift floors for the PPO update gate: SDPA backend swap, 1-ulp input nudge, and a float64 gradient reference."""
import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common import gpu_state
from ppo_prod import OUT, occupancy_guard, replay, reset, write_json
from parity.ppo_gate import compare
from ppo_paired import update_variant


@contextmanager
def ulp(alg):
    """Move one float32 input value by one unit in the last place."""
    value = alg.storage.returns
    flat = value.view(-1)
    i = int((flat != 0).nonzero()[0])
    old = flat[i].clone()
    flat[i] = torch.nextafter(old, torch.tensor(float("inf"), device=old.device))
    try:
        yield f"returns[{i}]"
    finally:
        flat[i] = old


class Stop(Exception):
    pass


@contextmanager
def ref64(alg):
    """Replace every MultiheadAttention (projections, softmax, output) with a float64 computation."""
    from contextlib import ExitStack
    def make(m):
        def fwd(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
                average_attn_weights=True, is_causal=False):
            with sdpa_kernel(SDPBackend.MATH):
                out, _ = F.multi_head_attention_forward(
                    query.transpose(0, 1).double(), key.transpose(0, 1).double(), value.transpose(0, 1).double(),
                    m.embed_dim, m.num_heads, m.in_proj_weight.double(), m.in_proj_bias.double(), None, None, False,
                    0.0, m.out_proj.weight.double(), m.out_proj.bias.double(), training=True, need_weights=False)
            return out.transpose(0, 1).float(), None
        return fwd
    with ExitStack() as stack:
        for m in alg._raw_actor.modules():
            if type(m) is torch.nn.MultiheadAttention:
                stack.enter_context(patch.object(m, "forward", make(m)))
        yield


def first_gradient(alg, name, initial, manifest, seed, args):
    """Gradient of the first minibatch loss from the restored state, before any optimizer step."""
    from ppo_evidence import observed_loop
    from ppo_prod import measure
    reset(alg, initial, manifest, seed)
    named = [(f"{n}.{k}", p) for n, mod in (("actor", alg.actor), ("critic", alg.critic))
             for k, p in mod.named_parameters()]
    got = {}
    def observe(loss, *terms):
        grads = torch.autograd.grad(loss, [p for _, p in named], retain_graph=False, allow_unused=True)
        got["g"] = {k: (g.detach().double().cpu() if g is not None else None) for (k, _), g in zip(named, grads)}
        raise Stop
    ctx = ref64(alg) if name == "ref64" else update_variant(alg, name)
    with ctx, observed_loop(alg, observe):
        try:
            measure(alg, args.device, norms=False)
        except Stop:
            pass
    return got["g"]


def grad_report(g, ref):
    def l2(a, b):
        return ((a - b).square().sum().sqrt() / b.square().sum().sqrt().clamp_min(1e-30)).item()
    keys = [k for k in ref if ref[k] is not None]
    total = (sum((g[k] - ref[k]).square().sum() for k in keys) / sum(ref[k].square().sum() for k in keys)).sqrt().item()
    return dict(total=total, per_tensor={k: l2(g[k], ref[k]) for k in keys})


def quantities(result):
    q = {k: v for k, v in result["maxima"].items()}
    q["returned"] = max(result["returned"].values())
    q["delta_l2"] = result["parameter_delta"]["relative_l2"]
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uuid", default="GPU-89df7924-6b0e-f2d1-b84b-28df43b483af")
    ap.add_argument("--batch", type=Path, default=OUT / "batch")
    ap.add_argument("--arms", nargs="*", default=["math", "ulp", "tiny"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--no-uuid-check", action="store_true")
    args = ap.parse_args()
    args.fast, args.permutation_seed = False, None
    args.out.mkdir(parents=True, exist_ok=True)
    before = gpu_state(args.device)
    if not args.no_uuid_check and before["uuid"] != args.uuid:
        raise SystemExit(75)
    torch.cuda.set_device(args.device)
    from ppo_evidence import gate_sample
    with occupancy_guard(args) as (samples, check):
        alg, initial, manifest = replay(args)
        report = dict(minibatches=alg.num_mini_batches, gpu=before, quantities={}, gradient={})
        for seed in args.seeds:
            for label in ("stock", *args.arms):
                check()
                run = SimpleNamespace(**vars(args))
                run.out = args.out / f"{label}-{seed}"
                run.out.mkdir(parents=True, exist_ok=True)
                run.permutation_seed = seed
                reset(alg, initial, manifest, seed)
                if label == "stock":
                    row = gate_sample(alg, run, initial, manifest)
                elif label == "ulp":
                    with ulp(alg) as where:
                        row = gate_sample(alg, run, initial, manifest)
                    report["ulp_site"] = where
                else:
                    with update_variant(alg, label):
                        row = gate_sample(alg, run, initial, manifest)
                row["gpu_before"] = gpu_state(args.device)
                write_json(run.out / "result.json", row)
                if label != "stock":
                    r = compare(args.out / f"stock-{seed}", run.out, initial["initial"])
                    report["quantities"][f"{label}-{seed}"] = quantities(r)
                    report["quantities"][f"{label}-{seed}"]["lr_identical"] = r["maxima"]["lr"] == 0
                    print(label, seed, report["quantities"][f"{label}-{seed}"], flush=True)
                write_json(args.out / "floor.json", report)
            if args.grad:
                grads = {n: first_gradient(alg, n, initial, manifest, seed, args) for n in ("ref64", "stock", "tiny")}
                report["gradient"][seed] = {n: grad_report(grads[n], grads["ref64"]) for n in ("stock", "tiny")}
                for n in ("stock", "tiny"):
                    print("grad", seed, n, report["gradient"][seed][n]["total"], flush=True)
                write_json(args.out / "floor.json", report)
    report["occupancy"] = samples
    write_json(args.out / "floor.json", report)


if __name__ == "__main__":
    main()
