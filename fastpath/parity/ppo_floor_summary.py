"""Summarise floors: stock-vs-X drift per gate quantity, worst over seeds, plus the cross-GPU comparison."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parity.ppo_gate import compare

root = Path(sys.argv[1])
batch = Path(sys.argv[2])
initial = torch.load(batch / "initial.pt", map_location="cpu", weights_only=False)["initial"]
rows = {}
def q(r):
    d = dict(r["maxima"]); d["returned"] = max(r["returned"].values()); d["delta_l2"] = r["parameter_delta"]["relative_l2"]
    return d
for arm, base, other in (("cross-gpu", root / "floor_a", root / "floor_c"),):
    rows[arm] = [q(compare(base / f"stock-{s}", other / f"stock-{s}", initial, same_gpu=False)) for s in (42, 43, 44)]
for arm, d in (("sdpa-math", "floor_a"), ("ulp", "floor_b"), ("tiny", "floor_a")):
    name = {"sdpa-math": "math"}.get(arm, arm)
    rows[arm] = [q(compare(root / d / f"stock-{s}" if (root / d / f"stock-{s}").exists() else root / "floor_a" / f"stock-{s}",
                           root / d / f"{name}-{s}", initial)) for s in (42, 43, 44)]
keys = list(rows["tiny"][0])
worst = {a: {k: max(r[k] for r in rs) for k in keys} for a, rs in rows.items()}
print("quantity", *worst, "tiny/crossgpu", sep="\t")
for k in keys:
    c = worst["cross-gpu"][k]; t = worst["tiny"][k]
    print(k, *(f"{worst[a][k]:.3g}" for a in worst), "n/a" if c == 0 else f"{t/c:.2f}", sep="\t")
(root / "floor_summary.json").write_text(json.dumps(dict(rows=rows, worst=worst), indent=1))
