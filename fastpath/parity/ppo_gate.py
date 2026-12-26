"""Compare real production updates with validated per-minibatch observations, on CPU."""
import argparse
import json
import math
import struct
from pathlib import Path

import torch


def rel(a, b):
    return abs(a-b) / max(abs(a), abs(b), 1e-12)


def compare(left, right, initial, same_gpu=True):
    a, b = (json.loads((p / "result.json").read_text()) for p in (left, right))
    x, y = (torch.load(p / "after.pt", map_location="cpu", weights_only=True) for p in (left, right))
    assert not same_gpu or a["gpu_before"]["uuid"] == b["gpu_before"]["uuid"]
    assert x["params"] == y["params"] and x["buffers"] == y["buffers"]
    def metrics(pairs):
        diff, nx, ny, same = 0., 0., 0., True
        for v, w in pairs:
            same &= torch.equal(v.reshape(-1).contiguous().view(torch.uint8),
                                w.reshape(-1).contiguous().view(torch.uint8))
            v, w = v.double(), w.double()
            diff += (v-w).square().sum().item()
            nx += v.square().sum().item()
            ny += w.square().sum().item()
        return dict(relative_l2=math.sqrt(diff)/max(math.sqrt(nx), math.sqrt(ny), 1e-12), exact=same)

    delta = metrics(((x["state"][g][k].double()-initial[g][k].double()),
                     (y["state"][g][k].double()-initial[g][k].double())) for g, k in x["params"])
    normalizers = metrics((x["state"][g][k], y["state"][g][k]) for g, k in x["buffers"])
    ox, oy = (v["state"]["optimizer_state_dict"] for v in (x, y))
    assert ox["state"].keys() == oy["state"].keys()
    adam = {k: metrics((ox["state"][i][k], oy["state"][i][k]) for i in ox["state"])
            for k in ("exp_avg", "exp_avg_sq", "step")}
    fields = {}
    scalars_exact = True
    for k in (*a["terms"], "actor", "critic", "lr"):
        vs, ws = ((d["terms"][k] if k in d["terms"] else d[k]) for d in (a, b))
        assert len(vs) == len(ws)
        scalars_exact &= struct.pack(f"!{len(vs)}d", *vs) == struct.pack(f"!{len(ws)}d", *ws)
        fields[k] = [rel(v, w) for v, w in zip(vs, ws)]
    returned = {}
    for k in ("losses", "stats"):
        assert a[k].keys() == b[k].keys()
        scalars_exact &= all(struct.pack("!d", v) == struct.pack("!d", b[k][n]) for n, v in a[k].items())
        returned.update({name: rel(v, b[k][name]) for name, v in a[k].items()})
    maxima = {k: max(v) for k, v in fields.items()}
    side_effects = (a["storage_step"] == b["storage_step"] == 0 and a["rng"] == b["rng"]
                    and a["permutation_sha256"] == b["permutation_sha256"]
                    and a["cpu_rng"] == b["cpu_rng"] and ox["param_groups"] == oy["param_groups"]
                    and a["observer_identical"] and b["observer_identical"] and adam["step"]["exact"])
    passed = (side_effects and normalizers["exact"] and maxima["lr"] == 0 and max(maxima.values()) <= 1e-5
              and delta["relative_l2"] <= 1e-4 and max(returned.values()) <= 1e-5)
    exact = (passed and scalars_exact and max(maxima.values()) == max(returned.values()) == 0 and delta["exact"]
             and all(v["exact"] for v in adam.values()))
    return dict(passed=passed, exact=exact, per_minibatch=fields, maxima=maxima, returned=returned,
                parameter_delta=delta, adam=adam, normalizers=normalizers, side_effects=side_effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    args = p.parse_args()
    initial = torch.load(args.batch / "initial.pt", map_location="cpu", weights_only=False)["initial"]
    results = {}
    for seed in (42, 43, 44):
        for arm in ("floor", "fast"):
            result = compare(args.root / f"stock-{seed}", args.root / f"{arm}-{seed}", initial)
            results[f"{arm}-{seed}"] = result
    (args.root / "gate.json").write_text(json.dumps(results, indent=2) + "\n")
    passed = all(r["passed"] and (r["exact"] or k.startswith("fast")) for k, r in results.items())
    worst = {key: max(r["maxima"][key] for r in results.values())
             for key in next(iter(results.values()))["maxima"]}
    worst["delta_l2"] = max(r["parameter_delta"]["relative_l2"] for r in results.values())
    worst["returned"] = max(max(r["returned"].values()) for r in results.values())
    for key in ("exp_avg", "exp_avg_sq"):
        worst[key] = max(r["adam"][key]["relative_l2"] for r in results.values())
    exact_count = sum(r["exact"] for r in results.values())
    print("PASS" if passed else "FAIL", f"exact={exact_count}/{len(results)}",
          *(f"{key}={value:.9g}" for key, value in worst.items()))
    raise SystemExit(0 if passed else 1)
