"""One stock Newton collision on each bank snapshot. Includes eager and graph-replay diagnostics."""
import json
import tempfile
import time
from pathlib import Path

import torch
import warp as wp

from common import gpu_state, parser, sync, task_env
from trace_analysis import measure, summarize


def main(args):
    args.out = args.out.resolve()
    with task_env(args) as env, torch.inference_mode():
        u = env.unwrapped
        b = u.sim.backend_manager.backend
        env.reset(seed=args.seed)
        horizon = min(b.num_substeps, b.cfg.collision_decimation or b.num_substeps)
        dt = float(horizon * b.solver_dt)
        def collide():
            b.collision_pipeline.collide(b.state_0, b.contacts, dt=dt)

        for _ in range(args.warmup):
            collide()
        sync(args.device)
        graph = b.capture(collide)
        def replay():
            wp.capture_launch(graph)
        for _ in range(args.warmup):
            replay()
        sync(args.device)
        ptrs = b.state_pointers()
        props = torch.cuda.get_device_properties(args.device)
        peak_bw = (2 * props.memory_clock_rate * 1000 * props.memory_bus_width / 8)
        result = dict(theoretical_bandwidth_GBps=peak_bw/1e9,
                      memory_clock_khz=props.memory_clock_rate, memory_bus_width_bits=props.memory_bus_width,
                      num_envs=u.num_envs, gpu=gpu_state(args.device), task=args.task, bank=str(args.bank),
                      seed=args.seed, dt=dt, warmup=args.warmup, repeats=args.repeats,
                      operation="One stock collision pipeline call on bank states, no integration or action.",
                      samples=dict(eager=[], graph=[]))
        for mode, fn in (("graph", replay), ("eager", collide)):
            for rep in range(args.repeats):
                env.reset(seed=args.seed + rep + 1)
                sync(args.device)
                if ptrs != b.state_pointers():
                    raise RuntimeError("Reset changed captured Newton state pointers")
                t = time.perf_counter()
                fn()
                sync(args.device)
                plain_ms = (time.perf_counter()-t)*1000
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    with torch.profiler.record_function("fastpath/collision"):
                        fn()
                        sync(args.device)
                with tempfile.TemporaryDirectory(dir=args.out) as td:
                    path = Path(td) / "trace.json"
                    prof.export_chrome_trace(str(path))
                    events = json.loads(path.read_text())["traceEvents"]
                row = measure(events, "collision", torch.device(args.device).index)
                if row["calls"] != 1:
                    raise RuntimeError(f"Expected one CPU collision marker, got {row['calls']}")
                if not row["launches"]:
                    raise RuntimeError("No collision kernels in CUPTI trace")
                row.update(plain_ms=plain_ms, gpu=gpu_state(args.device), bank_reset_seed=args.seed + rep + 1,
                           contact_count=int(b.contacts.rigid_contact_count.numpy()[0]))
                result["samples"][mode].append(row)
                (args.out / "result.json").write_text(json.dumps(result, indent=2)+"\n")
        result["summary"] = {mode: summarize(rows) for mode, rows in result["samples"].items()}
        (args.out / "result.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--warmup", default=10, type=int)
    p.add_argument("--repeats", default=3, type=int)
    main(p.parse_args())
