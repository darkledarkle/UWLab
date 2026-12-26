"""Warmed CUPTI scopes, optional graph-off diagnostic and independent graph-on phase markers."""
import contextlib
import json
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

from common import RGB, gpu_state, parser, sync, task_env
from trace_analysis import measure, stats, summarize


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def loop_iterations(ns, cap):
    a = np.stack(ns)
    return dict(samples=int(a.size), mean=float(a.mean()), p50=float(np.median(a)),
                p99=float(np.percentile(a, 99)), max=int(a.max()), hits_cap=int((a >= cap).sum()),
                substep_world_max=a.max(axis=1).tolist(), histogram=np.bincount(a.reshape(-1)).tolist(),
                per_world_policy_step_mean=float(a.sum(axis=0).mean()),
                sum_substep_world_max=int(a.max(axis=1).sum()))


def replace_bound(hooks, obj, method, replacement):
    """Some Isaac entity instances use slots. Patch the class and select only this receiver."""
    typ = type(obj)
    unbound = getattr(typ, method)
    @wraps(unbound)
    def dispatch(receiver, *args, **kw):
        if receiver is obj:
            return replacement(*args, **kw)
        return unbound(receiver, *args, **kw)
    hooks.enter_context(patch.object(typ, method, dispatch))


def graph_stages(env, actions, args):
    """Attach event nodes to the existing graph by recapturing it with identical solver operations.

    Each external event refers to one launch site and is overwritten on graph replay. Read it
    immediately after each backend._launch, before any later sim.step can reuse that site.
    """
    from mujoco_warp._src import constraint, solver
    u = env.unwrapped
    b = u.sim.backend_manager.backend
    d = b.solver.mjw_data
    cap = int(b.solver.mjw_model.opt.iterations)
    slots = defaultdict(list)
    # Preallocate before graph capture. The buffer addresses must remain valid during
    # host readback after replay. Each _launch is read before the next one uses them.
    substeps = b.num_substeps * u.cfg.decimation
    snapshots = [wp.empty_like(d.solver_niter) for _ in range(substeps)]
    snapshot_index = 0
    current_key = None
    current_step = None

    def wrapper(name, original, copy_niter=False):
        @wraps(original)
        def wrapped(*a, **kw):
            nonlocal snapshot_index
            if current_key is None or not b.device.is_capturing:
                return original(*a, **kw)
            start, stop = (wp.Event(device=b.device, enable_timing=True) for _ in range(2))
            slot = None
            if copy_niter:
                slot = snapshots[snapshot_index]
                snapshot_index += 1
            wp.record_event(start, external=True)
            output = original(*a, **kw)
            wp.record_event(stop, external=True)
            if slot is not None:
                wp.copy(slot, d.solver_niter)
            slots[current_key].append((name, start, stop, slot))
            return output
        return wrapped

    launch = b._launch

    def capture_key(key, fn):
        nonlocal current_key, snapshot_index
        replay = key in b.graphs
        if not replay:
            slots[key].clear()
        current_key = key
        snapshot_index = 0
        try:
            result = launch(key, fn)
        finally:
            current_key = None
        if current_step is not None and slots[key]:
            if not replay:
                raise RuntimeError(f"Graph {key!r} recaptured within measured step; timing events were not replayed")
            wp.synchronize_device(b.device)
            for tag, beg, end, iters in slots[key]:
                current_step["time"][tag] += wp.get_event_elapsed_time(beg, end)
                current_step["counts"][tag] += 1
                if iters is not None:
                    current_step["samples"].append(iters.numpy())
        return result

    with contextlib.ExitStack() as hooks:
        for obj, method, tag in [(b.collision_pipeline, "collide", "collision"),
                                 (b.solver_ops, "step", "solver_step_inclusive"),
                                 (solver, "solve", "constraint_solve"),
                                 (constraint, "make_constraint", "constraint_build")]:
            if obj is not None:
                wrapped = wrapper(tag, getattr(obj, method), tag == "solver_step_inclusive")
                if obj is solver or obj is constraint:
                    hooks.enter_context(patch.object(obj, method, wrapped))
                else:
                    replace_bound(hooks, obj, method, wrapped)
        replace_bound(hooks, b, "_launch", capture_key)
        b.invalidate_graph()
        # First replay runs eagerly and constructs the marked graph. Exclude it.
        env.step(next(actions))
        result = []
        diagnostics = []
        for i in range(2 * args.repeats):
            current_step = dict(time=Counter(), counts=Counter(), samples=[])
            checking = i >= args.repeats
            if checking:
                # Separate marked replays for coverage, excluded from the phase timings.
                # In pinned MJWarp _solver_iteration ends with exactly one _solve_done
                # (Newton) or _solve_search_update_cg_tiled (CG) on every loop pass.
                diagnostic = trace_step(env, next(actions), args, True)
            else:
                env.step(next(actions))
            t = dict(current_step["time"])
            if len(current_step["samples"]) != substeps:
                raise RuntimeError(f"Expected {substeps} solver substeps, captured {len(current_step['samples'])}")
            iters = loop_iterations(current_step["samples"], cap)
            if checking:
                physics = diagnostic["scopes"]["physics"]
                terminal = [k for k in physics["kernels"] if "_solve_done" in k["name"]
                            or "_solve_search_update_cg_tiled" in k["name"]]
                observed = sum(k["calls"] for k in terminal)
                expected = iters["sum_substep_world_max"]
                diagnostic["coverage"] = dict(expected_from_live_iterations=expected, traced_terminal_launches=observed,
                                              terminal_kernels=terminal, terminal_count_matches=(observed == expected),
                                              graph_conditional=bool(b.solver.mjw_model.opt.graph_conditional),
                                              iterations=iters, synced_physics_wall_ms=diagnostic["wall_ms"]["physics"],
                                              **{k: v for k, v in physics.items() if k not in ("kernels", "transfer_bytes")})
                diagnostics.append(diagnostic)
                continue
            t["solver_other"] = t["solver_step_inclusive"] - t["constraint_solve"] - t["constraint_build"]
            result.append(dict(ms=t, counts=dict(current_step["counts"]),
                               iterations=iters, gpu=gpu_state(args.device)))
        current_step = None
        b.invalidate_graph()
    return dict(cap=cap, method="External CUDA timing events inside recaptured stock graph; solver_niter copied after every solver substep.",
                repeats=result, conditional_coverage=diagnostics[0]["coverage"], coverage_traces=diagnostics,
                coverage_summary={scope: summarize([d["scopes"][scope] for d in diagnostics])
                                  for scope in ("physics", "policy")},
                ms={k: stats([r["ms"][k] for r in result]) for k in result[0]["ms"]})


class Scopes:
    """Bracket work with device synchronization so CUPTI timestamps can be clipped to CPU scopes."""

    def __init__(self, device, profiled):
        self.device = device
        self.profiled = profiled
        self.wall = Counter()
        self.calls = Counter()

    @contextlib.contextmanager
    def span(self, name):
        sync(self.device)
        marker = torch.profiler.record_function("fastpath/" + name) if self.profiled else contextlib.nullcontext()
        with marker:
            start = time.perf_counter()
            yield
            sync(self.device)
            self.wall[name] += (time.perf_counter()-start)*1000
        self.calls[name] += 1

    def wrap(self, original, label):
        @wraps(original)
        def wrapped(*a, **kw):
            name = label(*a, **kw) if callable(label) else label
            with self.span(name):
                return original(*a, **kw)
        return wrapped

    def install(self, hooks, env, rgb):
        u = env.unwrapped

        def hook(obj, method, name):
            replace_bound(hooks, obj, method, self.wrap(getattr(obj, method), name))

        if not rgb:
            hook(u.sim, "step", "physics")
            return
        om = u.observation_manager
        hook(om, "compute", "observations")
        for cfg in om._group_obs_term_cfgs["dino"]:
            if hasattr(cfg.func, "_features"):
                hook(cfg.func, "_features", "DINO_backbone")
        rc = u.sim.render_context
        hook(rc, "render_into_cameras", "render")
        hook(rc, "update_scene_state", "scene_sync")
        cameras = {name: u.scene.sensors[name] for name in ("side_camera", "wrist_camera")}
        renderers = {id(cam._renderer): cam._renderer for cam in cameras.values()}
        names = {(id(cam._renderer), cam._render_data): name for name, cam in cameras.items()}
        for name, cam in cameras.items():
            hook(cam, "_prepare_camera", "prepare/" + name)
        for r in renderers.values():
            hook(r, "render", lambda data, renderer=r: "camera/" + names[(id(renderer), data)])
            hook(r, "read_output", "publish")
        backends = {id(r.backend): r.backend for r in renderers.values()}
        for b in backends.values():
            original = b.refit_bvh

            def refit(timestamp, *, use_cuda_graph=True, backend=b, call=original):
                active = timestamp != backend.bvh_refit.timestamp or backend.device.is_capturing
                tag = "bvh_refit" if active else "bvh_cache_hit"
                with self.span(tag):
                    out = call(timestamp, use_cuda_graph=use_cuda_graph)
                return out
            replace_bound(hooks, b, "refit_bvh", refit)


def advance(env, action, args):
    if args.reset_render:
        return env.reset()
    return env.step(action)


def render_resources(u):
    """Read host-side handles only, outside the measured region."""
    resources = {}
    for name in ("side_camera", "wrist_camera"):
        camera = u.scene.sensors[name]
        data = camera._render_data
        backend = camera._renderer.backend
        bvh = backend.bvh_refit.data
        resources[name] = dict(camera_rays_ptr=data.camera_rays.ptr,
                               transforms_ptr=data.camera_transforms.ptr,
                               color_output_ptr=data.outputs.color_image.ptr,
                               shape_source_table_ptr=backend.model.shape_source_ptr.ptr,
                               camera_graph_id=id(data.graph[1]) if data.graph else None,
                               bvh_graph_id=id(bvh[1]) if bvh else None)
    return resources


def trace_step(env, action, args, profile):
    flags = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    scopes = Scopes(args.device, profile)
    profiler = torch.profiler.profile(activities=flags) if profile else contextlib.nullcontext()
    rgb = args.task == RGB
    before_render = render_resources(env.unwrapped) if rgb else None
    with contextlib.ExitStack() as hooks:
        scopes.install(hooks, env, rgb)
        with profiler:
            with scopes.span("reset" if args.reset_render else "policy"):
                advance(env, action, args)
    row = dict(gpu=gpu_state(args.device), wall_ms=dict(scopes.wall), calls=dict(scopes.calls))
    if rgb:
        row["render_resources_before"] = before_render
        row["render_resources_after"] = render_resources(env.unwrapped)
        required = {"DINO_backbone", "observations", "render", "camera/side_camera", "camera/wrist_camera"}
        missing = required - scopes.calls.keys()
        if missing:
            raise RuntimeError(f"Missing required RGB scopes {sorted(missing)}")
        costs = scopes.wall
        row["observation_excluding_render_prepare_and_DINO_ms"] = (
            costs["observations"] - costs["render"] - costs["DINO_backbone"]
            - costs["prepare/side_camera"] - costs["prepare/wrist_camera"])
        degradation = env.unwrapped.__dict__.get("_vision_degradation")
        if degradation is not None:
            row["frozen_views_after_call"] = degradation.frozen.sum(dim=0).tolist()
    if profile:
        with tempfile.TemporaryDirectory(dir=args.out) as temp:
            path = Path(temp) / "trace.json"
            profiler.export_chrome_trace(str(path))
            events = json.loads(path.read_text())["traceEvents"]
        row["scopes"] = {name: measure(events, name, torch.device(args.device).index)
                         for name in scopes.calls}
        actual = {k: v["calls"] for k,v in row["scopes"].items()}
        if actual != row["calls"]:
            raise RuntimeError(f"CPU marker counts {actual} disagree with method calls {row['calls']}")
        if not row["scopes"]["reset" if args.reset_render else "policy"]["launches"]:
            raise RuntimeError("Kineto exported zero CUPTI kernels for the selected GPU")
    return row


def run(args):
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.reset_render and args.task != RGB:
        raise ValueError("--reset-render requires RGB")
    if args.graph_off and args.task == RGB:
        raise ValueError("--graph-off is a physics diagnostic")

    def configure(cfg):
        if args.graph_off:
            cfg.sim.physics.use_cuda_graph = False

    out = args.out / "result.json"
    with task_env(args, configure=configure) as env, torch.inference_mode():
        u = env.unwrapped
        b = u.sim.backend_manager.backend
        torch.manual_seed(args.seed)
        env.reset()
        generator = torch.Generator(device="cpu").manual_seed(123)
        def actions():
            while True:
                yield (2 * torch.rand(args.num_envs, u.action_manager.total_action_dim, generator=generator) - 1).to(args.device)
        stream = actions()
        res = dict(num_envs=u.num_envs, gpu=gpu_state(args.device), task=args.task,
                   operation="bank reset and observation" if args.reset_render else "policy step",
                   args={k:str(v) for k,v in vars(args).items()}, nsys=shutil.which("nsys"),
                   graph=bool(b.cfg.use_cuda_graph), nv=int(b.solver.mjw_model.nv), solver_cap=int(b.solver.mjw_model.opt.iterations),
                   substeps=int(b.num_substeps), decimation=int(u.cfg.decimation), kineto_available=torch.autograd.kineto_available(),
                   available_activities=[str(a) for a in torch.profiler.supported_activities()])
        if args.task == RGB:
            res["cameras"] = {}
            for name in ("side_camera","wrist_camera"):
                c = u.scene.sensors[name]
                r = c._renderer
                res["cameras"][name] = dict(height=c.cfg.height,width=c.cfg.width,model_tri_count=r.backend.model.tri_count,
                    model_shape_count=r.backend.model.shape_count,particle_count=r.backend.model.particle_count,
                    geometry_offsets=bool(r.backend.geometry_offsets),graph=r.cfg.use_cuda_graph,
                    shadows=r.cfg.enable_shadows, textures=r.cfg.enable_textures,
                    outputs=list(c.cfg.data_types))
        # Keep model/device evidence even if the native step faults during warmup.
        res["initial_gpu"] = gpu_state(args.device)
        write(out, res)
        for i in range(args.warmup):
            try:
                advance(env, next(stream), args)
                sync(args.device)
            except Exception as exc:
                res["failure"] = dict(stage="warmup", step=i, error=repr(exc))
                write(out, res)
                raise
        res["gpu"] = gpu_state(args.device)
        res["plain_repeats"] = [trace_step(env, next(stream), args, False) for _ in range(args.repeats)]
        write(out, res)
        res["traces"] = []
        for _ in range(args.repeats):
            row = trace_step(env, next(stream), args, True)
            res["traces"].append(row)
            write(out, res)
        scopes = set.intersection(*(set(row["scopes"]) for row in res["traces"]))
        res["summary"] = {name: summarize([r["scopes"][name] for r in res["traces"]]) for name in sorted(scopes)}
        write(out, res)
        if args.task != RGB and not args.graph_off:
            # CUPTI may not resolve dynamic child graph nodes in a graph registered
            # before CUPTI initialized. Recapture a stock graph, with no event/copy
            # instrumentation, and repeat the trace after the first profiler cycle.
            b.invalidate_graph()
            env.step(next(stream))
            recaptured = [trace_step(env, next(stream), args, True) for _ in range(args.repeats)]
            res["post_cupti_recapture"] = dict(traces=recaptured,
                summary={scope: summarize([r["scopes"][scope] for r in recaptured])
                         for scope in ("physics", "policy")})
            write(out, res)
            res["graph_stages"] = graph_stages(env, stream, args)
        write(out, res)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--warmup", type=int, default=12)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--graph-off", action="store_true")
    p.add_argument("--reset-render", action="store_true", help="Measure RGB inside repeated unmodified bank resets; no physics transitions.")
    run(p.parse_args())
