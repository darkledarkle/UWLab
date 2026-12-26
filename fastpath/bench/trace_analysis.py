"""Summarize synchronized Kineto CPU ranges and the union of CUPTI device intervals."""
from collections import Counter, defaultdict
from statistics import mean, stdev


def stats(values):
    return dict(mean=mean(values), std=stdev(values) if len(values) > 1 else 0.,
                min=min(values), max=max(values))


def union_us(intervals):
    occupied = 0.
    end = float("-inf")
    for lo, hi in sorted(intervals):
        occupied += max(0., hi - max(end, lo))
        end = max(end, hi)
    return occupied


def measure(events, label, device):
    ranges = [(e["ts"], e["ts"] + e["dur"]) for e in events
              if e.get("name") == "fastpath/" + label and e.get("ph") == "X"
              and e.get("cat") == "user_annotation"]
    gpu = [e for e in events if e.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy")
           and e.get("ph") == "X" and int(e["args"].get("device", e["pid"])) == device]
    kernels = Counter()
    counts = Counter()
    transfers = Counter()
    kernel_union = activity_union = 0.
    for start, stop in ranges:
        kernel_intervals, activity_intervals = [], []
        for e in gpu:
            left, right = max(e["ts"], start), min(e["ts"] + e["dur"], stop)
            if right <= left:
                continue
            activity_intervals.append((left, right))
            name = e["name"]
            if e["cat"] == "kernel":
                kernels[name] += (right - left) / 1000
                counts[name] += 1
                kernel_intervals.append((left, right))
            else:
                transfers[name] += int(e["args"].get("bytes", 0))
        kernel_union += union_us(kernel_intervals) / 1000
        activity_union += union_us(activity_intervals) / 1000
    wall = sum(stop - start for start, stop in ranges) / 1000
    return dict(calls=len(ranges), wall_ms=wall, launches=counts.total(), kernels_sum_ms=kernels.total(),
                kernels_union_ms=kernel_union, other_gpu_activity_ms=activity_union-kernel_union,
                outside_recorded_kernels_ms=wall-kernel_union, no_recorded_gpu_activity_ms=wall-activity_union,
                transfer_bytes=dict(transfers), kernels=[dict(name=n, ms=t, calls=counts[n])
                                                         for n, t in kernels.most_common()])


def summarize(rows):
    scalar = {k: stats([r[k] for r in rows]) for k, v in rows[0].items() if isinstance(v, (int,float))}
    kernels = defaultdict(list)
    for i, row in enumerate(rows):
        for k in row["kernels"]:
            if not kernels[k["name"]]:
                kernels[k["name"]] = [0.] * len(rows)
            kernels[k["name"]][i] = k["ms"]
    ordered = sorted(kernels.items(), key=lambda x: -sum(x[1]))
    scalar["top15_kernels_ms"] = [dict(name=k, **stats(v)) for k, v in ordered[:15]]
    return scalar
