"""Compare two renders at identical recorded scene states, without advancing physics."""
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import warp as wp

from common import OUT, RGB, gpu_state, parser, sync, task_env
from reference.render_capture import LIGHTS, VIEWS, VISION, dino_term


def assign(dst, values):
    tensor = wp.to_torch(dst) if isinstance(dst, wp.array) else dst
    tensor.copy_(torch.as_tensor(values, device=tensor.device, dtype=tensor.dtype))


def setup_scene(u, term, cameras, native):
    assign(cameras[0]._renderer.backend.model.shape_color, native["shape_color"])
    assign(term.gain, native["gain"])
    for key in VISION:
        assign(getattr(term.degradation, key), native[key])
    for view, cam in zip(VIEWS, cameras):
        ctx = cam._renderer.newton_sensor._render_context
        for key in LIGHTS:
            assign(getattr(ctx, "_lights_" + key), native[view + "_light_" + key])


def restore_original(u, cameras, archive, meta, step):
    from uwlab_tasks.manager_based.manipulation.nist.utils.state_ops import set_reset_state

    # Initial colors in the round-one constant dump hold until that world's next reset.
    # Use companion colors only for reset worlds, whose new draw was not archived.
    world = archive["shape_world"]
    reset = archive["ever_reset"][step - 1]
    use_original = (world < 0) | ~reset[world.clip(min=0)]
    colors = wp.to_torch(cameras[0]._renderer.backend.model.shape_color)
    mask = torch.as_tensor(use_original, device=u.device)
    colors[mask] = torch.as_tensor(archive["initial_colors"][use_original], device=u.device)
    ids = torch.arange(u.num_envs, device=u.device)
    state = torch.as_tensor(archive["reset_state"][step - 1], device=u.device)
    set_reset_state(u, state, ids, meta["reset_assets"], is_relative=True)
    u.sim.forward()
    for name, cam in zip(VIEWS, cameras):
        d = cam._data
        assign(d.pos_w.torch, archive[name + "_pos_w"][step - 1])
        assign(d.quat_w_world.torch, archive[name + "_quat_xyzw"][step - 1])
        cam._renderer.update_camera(cam._render_data, d.pos_w, d.quat_w_world, d.intrinsic_matrices)


def render(u, cameras, poison):
    for cam in cameras:
        cam._data.output["rgb"].torch.fill_(poison)
        cam._renderer.backend.bvh_refit.timestamp = -1
    requests = [(c._renderer, c._render_data, c._data) for c in cameras]
    u.sim.render_context.render_into_cameras(requests, u.sim.get_physics_step_count())
    return [cam._data.output["rgb"].torch[..., :3].clone() for cam in cameras]


def encode(term, rgb, vi, seed, ids=None):
    # Match the task's input operations. Score all images explicitly, even for a camera
    # whose features would be held. The same noise draw is used for both sides.
    device = rgb.device
    with torch.random.fork_rng(devices=[device]):
        torch.cuda.default_generators[device.index].manual_seed(seed)
        if ids is not None:
            rgb = rgb[ids]
        image = rgb.permute(0, 3, 1, 2).float() / 255.0
        if term.exposure:
            gain = term.gain[:, vi] if ids is None else term.gain[ids, vi]
            image = (image * gain).clamp(0.0, 1.0)
        if term.degradation is not None:
            image = term.degradation.degrade(vi, image, ids)
        x = ((image - term.mean) / term.std).to(torch.bfloat16)
        tokens = term._features(x)[:, term.model.num_prefix_tokens:].to(term.store_dtype)
        if term.encode == term.model.forward_features:
            raise RuntimeError("DINO fell back to the eager encoder during replay")
        return tokens


def distance(a, b):
    # Half squared Euclidean distance on the unit sphere equals 1 - cosine;
    # it also gives exactly zero for identical features without cancellation.
    norm = torch.nn.functional.normalize
    d = norm(a.flatten(1).double(), dim=1) - norm(b.flatten(1).double(), dim=1)
    return (0.5 * d.square().sum(1)).cpu().numpy()


class Errors:
    def __init__(self):
        self.hist = np.zeros(256, np.int64)
        self.worst_channel_hist = np.zeros_like(self.hist)
        self.cos = []

    def add(self, a, b, cos=None):
        if torch.is_tensor(a):
            a = a.cpu().numpy()
        if torch.is_tensor(b):
            b = b.cpu().numpy()
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
        self.hist += np.bincount(diff.ravel(), minlength=256)
        self.worst_channel_hist += np.bincount(diff.max(-1).ravel(), minlength=256)
        if cos is not None:
            self.cos.extend(cos.tolist())

    def summary(self):
        def stats(h):
            return {"mean": float(np.average(np.arange(h.size), weights=h)),
                    "p99": int(np.searchsorted(h.cumsum(), 0.99 * h.sum())),
                    "max": int(np.flatnonzero(h)[-1])}

        h = self.worst_channel_hist
        out = {"pixels": int(h.sum()), "fraction_pixels_differing": float((h.sum() - h[0]) / h.sum()),
               "absolute_channel_error": stats(self.hist), "absolute_pixel_max_channel_error": stats(h)}
        if self.cos:
            cos = np.array(self.cos)
            if not np.isfinite(cos).all():
                raise ValueError("non-finite DINO cosine distances")
            out["dino_cosine_distance"] = {"images": len(cos), "mean": float(cos.mean()),
                                           "p99": float(np.quantile(cos, .99)), "max": float(cos.max())}
        return out


def compare_proposals(args, u, term, cameras, archive, meta):
    """Compare diagnostic renderer options and archived stock processes under matched DINO preprocessing."""
    from bench.render_attribution import draw_proposals

    errors = {}
    frame_errors = []
    floor = json.loads(args.gate.read_text())["comparison"]["all"]
    for step in meta["image_steps"]:
        with np.load(args.capture / f"scene_{step:03}.npz") as native:
            setup_scene(u, term, cameras, native)
            restore_original(u, cameras, archive, meta, step)
            baseline = render(u, cameras, 57)
            frame = {"step": step, "views": {}}
            saved = {}
            for vi, (view, cam) in enumerate(zip(VIEWS, cameras)):
                seed = 981 + 2 * step + vi
                image_a = baseline[vi]
                fa = encode(term, image_a, vi, seed)
                saved[view + "_stock"] = image_a.cpu().numpy()
                frame["views"][view] = {}
                for label, image_b in draw_proposals(cam):
                    fb = encode(term, image_b, vi, seed)
                    cos = distance(fa, fb)
                    errors.setdefault(label, [Errors(), Errors()])[vi].add(image_a, image_b, cos)
                    saved[view + "_" + label] = image_b.cpu().numpy().copy()
                    frame["views"][view][label] = {"differing_pixels": int((image_a != image_b).any(-1).sum()),
                                                   "max_image_dino_distance": float(cos.max())}
                if args.compare_stock_runs:
                    # These images were rendered by independent stock processes, with identical inputs.
                    earlier, later = args.compare_stock_runs
                    name = f"images_{step:03}.npz"
                    key = view + "_stock"
                    with np.load(earlier / name) as a, np.load(later / name) as b:
                        ia = torch.as_tensor(a[key], device=u.device)
                        ib = torch.as_tensor(b[key], device=u.device)
                        paired_fast = torch.as_tensor(b[view + "_test"], device=u.device)
                    ids = torch.as_tensor(np.flatnonzero(~native["frozen"][:, vi]), device=u.device)
                    if ids.numel():
                        # Use exactly the batch rows an online DINO pass would see, including its
                        # row-selective noise, exposure, blur, occlusion and compiled batch shape.
                        consumed_cos = distance(encode(term, ib, vi, seed, ids),
                                                encode(term, paired_fast, vi, seed, ids))
                        errors.setdefault("paired_live_batches", [Errors(), Errors()])[vi].add(
                            ib[ids], paired_fast[ids], consumed_cos)
                    cos = distance(encode(term, ia, vi, seed), encode(term, ib, vi, seed))
                    errors.setdefault("independent_stock", [Errors(), Errors()])[vi].add(ia, ib, cos)
            np.savez_compressed(args.out / f"proposal_images_{step:03}.npz", **saved)
            frame_errors.append(frame)
            print(json.dumps(frame), flush=True)
    result = {"reference": str(args.reference), "gpu": gpu_state(args.device), "stock_gate": str(args.gate),
              "stock_runs": [str(d) for d in (args.compare_stock_runs or [])], "worlds": u.num_envs,
              "steps": meta["image_steps"], "per_frame": frame_errors, "comparisons": {}}
    for label, error_views in errors.items():
        stats = {v: e.summary() for v, e in zip(VIEWS, error_views)}
        result["comparisons"][label] = {"metrics": stats, "within_paired_gate":
            all(within_gate(stats[v], floor[v]) for v in VIEWS)}
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    for label, entry in result["comparisons"].items():
        print(label, entry, flush=True)


def within_gate(measured, floor):
    return (measured["fraction_pixels_differing"] <= floor["fraction_pixels_differing"]
            and all(measured[k][s] <= floor[k][s]
                    for k in ("absolute_channel_error", "absolute_pixel_max_channel_error", "dino_cosine_distance")
                    for s in ("mean", "p99", "max")))


def run(args, archive, meta):
    with task_env(args) as env, torch.inference_mode():
        env.reset(seed=meta["env_seed"])
        u = env.unwrapped
        cameras = [u.scene.sensors[v] for v in VIEWS]
        term = dino_term(u)
        for name, cam in zip(VIEWS, cameras):
            np.testing.assert_array_equal(cam._data.intrinsic_matrices.torch.cpu().numpy(),
                                          archive[name + "_intrinsics"])
        if args.proposal_metrics:
            compare_proposals(args, u, term, cameras, archive, meta)
            return
        comparisons = {name: [Errors(), Errors()] for name in (
            "companion_reproduction", "original_archived_images", "all", "consumed")}
        per_frame = []
        for idx, step in enumerate(meta["image_steps"]):
            with np.load(args.capture / f"scene_{step:03}.npz") as n:
                setup_scene(u, term, cameras, n)
                assign(cameras[0]._renderer.backend.state_0.body_q, n["body_q"])
                for view, cam in zip(VIEWS, cameras):
                    assign(cam._render_data.camera_transforms, n[view + "_native_tf"])
                native = render(u, cameras, 55)
                np.testing.assert_array_equal(cameras[0]._renderer.backend.state_0.body_q.numpy(),
                                              n["body_q"], err_msg="Scene provider replaced restored bodies")
                for view, cam in zip(VIEWS, cameras):
                    np.testing.assert_array_equal(cam._render_data.camera_transforms.numpy(),
                                                  n[view + "_native_tf"])
                for vi, view in enumerate(VIEWS):
                    comparisons["companion_reproduction"][vi].add(native[vi], n[view + "_image"])
                restore_original(u, cameras, archive, meta, step)
                baseline = render(u, cameras, 91)
                live = ~n["frozen"]
                with fast_context(u, args.renderer) as selected:
                    if selected is not None and hasattr(selected, "consume"):
                        # Request exactly the rows consumed at this step. Poison in frozen rows proves
                        # they were skipped. A later raw reader must be able to recover its pixels.
                        mask = torch.as_tensor(live, device=u.device)
                        with selected.consume(mask):
                            subset = render(u, cameras, 173)
                        for vi, cam in enumerate(cameras):
                            frozen = ~mask[:, vi]
                            if frozen.any() and not torch.all(subset[vi][frozen] == 173):
                                raise AssertionError("Frozen rows were overwritten")
                        candidate = [c.data.output["rgb"].torch[..., :3].clone() for c in cameras]
                        # An unscoped render models a consumer requesting every native RGB row.
                        direct = render(u, cameras, 47)
                        for vi in range(len(cameras)):
                            if not torch.equal(direct[vi], candidate[vi]):
                                raise AssertionError("Lazy completion differs from full raw request")
                    else:
                        candidate = render(u, cameras, 173)
                        subset = candidate
                saved = {}
                row = {"step": step}
                for vi, view in enumerate(VIEWS):
                    a, b = baseline[vi], candidate[vi]
                    ar = archive[view + "_rgb"][idx]
                    comparisons["original_archived_images"][vi].add(a[meta["image_envs"]], ar)
                    seed = 981 + 2 * step + vi
                    features_a = encode(term, a, vi, seed)
                    features_b = encode(term, b, vi, seed)
                    cos = distance(features_a, features_b)
                    # Verify that every actually consumed row survives the sparse request unchanged
                    # before completion supplies the raw-reader image.
                    selected_rows = torch.as_tensor(live[:, vi], device=u.device)
                    if not torch.equal(subset[vi][selected_rows], b[selected_rows]):
                        raise AssertionError("Completion changed live image rows")
                    ids = torch.nonzero(selected_rows, as_tuple=True)[0]
                    if ids.numel():
                        consumed_cos = distance(encode(term, a, vi, seed, ids),
                                                encode(term, subset[vi], vi, seed, ids))
                        comparisons["consumed"][vi].add(a[ids], subset[vi][ids], consumed_cos)
                    a, b = a.cpu().numpy(), b.cpu().numpy()
                    comparisons["all"][vi].add(a, b, cos)
                    mask = live[:, vi]
                    saved[view + "_stock"] = a
                    saved[view + "_test"] = b
                    saved[view + "_live"] = mask
                    row[view] = {"live": int(mask.sum()), "differing_pixels": int((a != b).any(-1).sum()),
                                 "max_image_dino_distance": float(max(cos))}
                np.savez_compressed(args.out / f"images_{step:03}.npz", **saved)
                per_frame.append(row)
                print(json.dumps(row), flush=True)
        sync(args.device)
        result = {"reference": str(args.reference), "capture": str(args.capture), "renderer": args.renderer,
                  "gpu": gpu_state(args.device), "worlds": u.num_envs, "steps": meta["image_steps"],
                  "cosine": "one flattened array of task DINO patch tokens per world and view",
                  "comparison": {key: {v: e.summary() for v, e in zip(VIEWS, errs)}
                                 for key, errs in comparisons.items()}, "per_frame": per_frame}
        if args.gate:
            floor = json.loads(args.gate.read_text())["comparison"]
            result["passes_stock_gate"] = all(
                within_gate(result["comparison"][kind][v], floor[kind][v])
                for kind in ("all", "consumed") for v in VIEWS)
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print("gate:", result.get("passes_stock_gate", "measured stock floor"), result["comparison"]["all"])
        if result.get("passes_stock_gate") is False:
            raise SystemExit(2)


def fast_context(u, renderer):
    if renderer == "fast":
        from src.render import fast_renderer
        return fast_renderer(u)
    return nullcontext()


if __name__ == "__main__":
    p = parser(__doc__)
    p.set_defaults(task=RGB, num_envs=64)
    p.add_argument("--reference", type=Path, default=OUT / "pinned_ref_a")
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--renderer", choices=("stock", "fast"), default="stock")
    p.add_argument("--gate", type=Path)
    p.add_argument("--proposal-metrics", action="store_true", help="Measure full-resolution differences of diagnostic variants")
    p.add_argument("--compare-stock-runs", nargs=2, type=Path, metavar=("FIRST", "SECOND"),
                   help="Also encode the stock images saved by two independent processes")
    a = p.parse_args()
    if a.compare_stock_runs and not a.proposal_metrics:
        p.error("--compare-stock-runs requires --proposal-metrics")
    if a.proposal_metrics and (a.renderer != "stock" or not a.gate):
        p.error("proposal diagnostics require a stock renderer and measured --gate")
    if a.compare_stock_runs:
        a.compare_stock_runs = [d.resolve(strict=True) for d in a.compare_stock_runs]
    a.reference, a.capture = a.reference.resolve(), a.capture.resolve()
    a.gate = a.gate.resolve(strict=True) if a.gate else None
    if a.renderer == "fast" and not a.gate:
        p.error("fast renderer requires the measured stock --gate")
    meta = json.loads((a.reference / "result.json").read_text())
    capture = json.loads((a.capture / "capture.json").read_text())
    if (a.num_envs != meta["env_count"] or a.task != meta["task"]
            or capture["reference"] != str(a.reference) or capture["steps"] != meta["image_steps"]):
        p.error("capture must be a companion of this reference with matching environment and world count")
    with np.load(a.reference / "rollout.npz") as z:
        # Materialize once; indexing NpzFile repeatedly inflates each entire field each time.
        keys = ["reset_state", *(v + s for v in VIEWS for s in ("_pos_w", "_quat_xyzw", "_rgb"))]
        archive = {k: z[k] for k in keys}
        archive["ever_reset"] = np.logical_or(z["terminated"], z["truncated"]).cumsum(axis=0) > 0
        with np.load(a.reference / "constants.npz") as constants:
            archive["initial_colors"] = constants["newton/shape_color"]
            archive["shape_world"] = constants["newton/shape_world"]
            for view in VIEWS:
                archive[view + "_intrinsics"] = constants[view + "/intrinsic_matrices"]
        run(a, archive, meta)
