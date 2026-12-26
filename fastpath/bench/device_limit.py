"""Same-device calibration for interpreting the ceilings (nominal bytes and FLOPs)."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from common import gpu_state
import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--device", required=True)
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
torch.cuda.set_device(args.device)
d = args.device


def measure(op, scale):
    for _ in range(6):
        op()
    torch.cuda.synchronize(d)
    rates = []
    gpu = []
    for _ in range(5):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(16):
            op()
        b.record()
        b.synchronize()
        rates.append(scale * 16 / (a.elapsed_time(b) * 1e-3))
        gpu.append(gpu_state(d))
    return dict(samples=rates, mean=mean(rates), std=stdev(rates), min=min(rates), max=max(rates), gpu=gpu)


n = 4096
src = torch.rand(2**26, device=d)
dst = torch.empty_like(src)
limits = dict(num_envs=0, gpu=gpu_state(d),
              copy_gb_s=measure(lambda: dst.copy_(src), 2 * src.nbytes / 1e9))
del src, dst
torch.set_float32_matmul_precision("highest")
for dtype in (torch.float32, torch.bfloat16):
    a = torch.randn((n, n), dtype=dtype, device=d)
    b = torch.randn_like(a)
    c = torch.empty_like(a)
    limits[f"{dtype}_tflop_s"] = measure(lambda: torch.mm(a, b, out=c), 2*n**3 / 1e12)
    del a, b, c
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "result.json").write_text(json.dumps(limits, indent=2) + "\n")
print("Calibration", {k: v["mean"] for k, v in limits.items() if isinstance(v, dict) and "mean" in v})
