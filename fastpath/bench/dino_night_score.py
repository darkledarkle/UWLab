"""Score DINO encoder options: ms per policy step (2,048 envs, both cameras, task chunking) and cosine vs stock.

Usage: python fastpath/bench/dino_night_score.py OPTION [OPTION ...] --device cuda:0 [--steps 24] [--scenes 11]
OPTION is a '+'-joined spec from fastpath/src/dino/night_options.py (e.g. fp16, cl, compile=cd, pad=64+static).
Stock and each option alternate step by step in this one process after warm-up. Prints one row per option and
appends it to <out>/rows.jsonl. Images: the saved real task renders ($DINO_CAPTURE, 11 scenes from fastpath/reference/render_capture.py), degraded and
normalised by the task's own term. Cosine is per patch token over the 64 unique worlds of each view and scene,
on the tokens the policy consumes (prefix tokens dropped, BF16).
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

import numpy as np
import torch

from common import ROOT, gpu_state
from src.dino.night_options import build
from src.dino.probe import CAPTURE, make_term, preprocessed_chunks

OUT = ROOT / "logs/probes/dino_night"
SHAPES = ((1647, 1643), (1535, 1755), (1759, 1531))


def foreign(uuid):
    out = os.popen("nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader").read().split("\n")
    return [l for l in out if l.startswith(uuid) and int(l.split(",")[1]) != os.getpid()]


def alone(uuid, wait_s=3600):
    t = time.time()
    while foreign(uuid):
        if time.time() - t > wait_s:
            return False
        time.sleep(10)
    return True


def consume(term, fn, chunks):
    m = getattr(fn, "merge", 0)
    if m:
        x = torch.cat(chunks)
        toks = torch.cat([fn(x[i:i + m]) for i in range(0, len(x), m)])
    else:
        toks = torch.cat([fn(c) for c in chunks])
    return toks[:, term.model.num_prefix_tokens:].to(torch.bfloat16)


def timed(a, term, stock, fn, shape_sets, ts, to, uuid):
    dirty = False
    for i in range(a.steps):
        ch = shape_sets[i % len(shape_sets)]
        for which in (("s", "o") if i % 2 == 0 else ("o", "s")):
            f = stock if which == "s" else fn
            torch.cuda.synchronize(a.device); t = time.perf_counter()
            consume(term, f, ch)
            torch.cuda.synchronize(a.device)
            (ts if which == "s" else to).append((time.perf_counter() - t) * 1000)
        if i % 4 == 0 and foreign(uuid):
            dirty = True
            break
    return dirty or bool(foreign(uuid))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("options", nargs="+")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--scenes", type=int, default=11)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--no-quality", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    st = gpu_state(a.device)
    print("GPU", json.dumps(st), flush=True)
    torch.cuda.set_device(a.device)
    torch.manual_seed(42)
    env, term = make_term(a.device, 2048)
    torch.backends.cudnn.benchmark = False
    scenes = sorted(CAPTURE.glob("scene_*.npz"))[: a.scenes]
    with torch.inference_mode():
        stock = build("stock", term)
        fns = {o: build(o, term) for o in a.options}
        # quality set: first 64 unique worlds of each view for each scene
        qual = []
        for s in scenes:
            ch = preprocessed_chunks(env, term, s, SHAPES[0])
            qual.append([c.clone() for c in ch])
        shape_sets = [preprocessed_chunks(env, term, scenes[0], c) for c in SHAPES]
        torch.cuda.synchronize(a.device)
        ref = [[stock(c) for c in ch] for ch in qual]
        ref = [torch.cat(r)[:, term.model.num_prefix_tokens:].to(torch.bfloat16) for r in ref]
        n0 = len(qual[0][0]) + len(qual[0][1])  # view 0 images
        sel = np.r_[0:64, n0:n0 + 64]
        rows = []
        for o in a.options:
            fn = fns[o]
            t0 = time.perf_counter()
            for ch in shape_sets:  # warm-up (compiles, shape specialisation) on every shape set
                for _ in range(3):
                    consume(term, stock, ch); consume(term, fn, ch)
            torch.cuda.synchronize(a.device)
            warm = time.perf_counter() - t0
            for attempt in range(30):
                alone(st["uuid"])
                ts, to, dirty = [], [], False
                dirty = timed(a, term, stock, fn, shape_sets, ts, to, st["uuid"])
                if not dirty:
                    break
            else:
                print("could not get an uncontended timing", flush=True)
            for _ in ():
                pass
            row = dict(valid=not dirty, option=o, stock_ms=statistics.median(ts), option_ms=statistics.median(to),
                       option_ms_mean=statistics.mean(to), warm_s=round(warm, 1))
            if not a.no_quality:
                cos = []
                for ch, r in zip(qual, ref):
                    out = consume(term, fn, ch)
                    c = torch.nn.functional.cosine_similarity(out[sel].double(), r[sel].double(), dim=-1)
                    cos.append(c.flatten().cpu().numpy())
                cos = np.concatenate(cos)
                row.update(mean=float(cos.mean()), p1=float(np.quantile(cos, 0.01)), min=float(cos.min()), n=int(cos.size))
            row["gpu"] = gpu_state(a.device)
            print(f"ROW {o}: stock {row['stock_ms']:.1f} ms  option {row['option_ms']:.1f} ms  "
                  f"{'VALID' if row['valid'] else 'INVALID'} mean {row.get('mean', float('nan')):.5f}  p1 {row.get('p1', float('nan')):.5f}", flush=True)
            with open(a.out / "rows.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            rows.append(row)


if __name__ == "__main__":
    main()
