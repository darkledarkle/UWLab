"""Measure Newton's unmodified ray kernel on one fixed, warmed RGB scene."""
from collections import Counter
from dataclasses import asdict, replace
import json
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp
from newton import GeoType
from newton.sensors import SensorCamera

from common import RGB, gpu_state, parser, sync, task_env


@wp.kernel
def mesh_triangles(ids: wp.array[wp.uint64], counts: wp.array[int]):
    i = wp.tid()
    mesh = wp.mesh_get(ids[i])
    counts[i] = mesh.indices.shape[0] // 3


@wp.kernel
def expand_nearest(src: wp.array3d[wp.uint32], dest: wp.array3d[wp.uint32]):
    w, y, x = wp.tid()
    dest[w, y, x] = src[w, y // 2, x // 2]


@wp.kernel
def write_zero(dest: wp.array3d[wp.uint32]):
    w, y, x = wp.tid()
    dest[w, y, x] = wp.uint32(0)


def draw_proposals(camera):
    """Yield diagnostic images on the current, already-refitted scene for replay scoring."""
    renderer, rd = camera._renderer, camera._render_data
    sensor = renderer.newton_sensor
    rays, poses = rd.camera_rays, rd.camera_transforms
    cfg = rd.render_config
    clear = SensorCamera.ClearData(clear_color=rd.clear_color)
    image = wp.empty_like(rd.outputs.color_image)

    def draw(ray_bundle, config, output):
        sensor.update(renderer.backend.state_0, poses, ray_bundle, clear_data=clear,
                      render_config=config, color_image=output)

    def rgb():
        # Match Newton's little-endian packed RGBA output as published by the sensor.
        packed = wp.to_torch(image)
        return packed.view(torch.uint8).reshape(*image.shape, 4)[..., :3].clone()

    for label, overrides in (("no_shadows", dict(enable_shadows=False)),
                             ("no_textures", dict(enable_textures=False))):
        draw(rays, replace(cfg, **overrides), image)
        yield label, rgb()
    h, w = rays.shape[:2]
    assert h % 2 == 0 and w % 2 == 0
    device = rays.device
    half_rays = wp.array(np.ascontiguousarray(rays.numpy()[::2, ::2]), dtype=wp.vec3f, device=device)
    half_image = wp.empty((len(poses), h // 2, w // 2), dtype=wp.uint32, device=device)
    draw(half_rays, cfg, half_image)
    wp.launch(expand_nearest, image.shape, [half_image, image], device=device)
    yield "stride_2_nearest", rgb()


def geometry(ctx):
    model = ctx.model
    active = model._bvh_shape_active_leaves.numpy()[:model.bvh_shape_count_enabled]
    active = active[active != np.uint32(0xffffffff)]
    kinds = ctx._get_shape_render_type().numpy()[active]
    worlds = model.shape_world.numpy()[active]
    pointers = model.shape_source_ptr.numpy()[active][kinds == int(GeoType.MESH)]
    mesh_ids, instances = np.unique(pointers, return_counts=True)
    counts = wp.empty(len(mesh_ids), dtype=int, device=ctx.device)
    if len(mesh_ids):
        wp.launch(mesh_triangles, len(mesh_ids), [wp.array(mesh_ids, dtype=wp.uint64, device=ctx.device), counts],
                  device=ctx.device)
    triangles = counts.numpy()
    return dict(shapes=model.shape_count, shape_bvh_leaves=model.bvh_shape_count_enabled, active_shapes=len(active),
                shape_types={GeoType(i).name: int(n) for i, n in Counter(kinds).items()},
                global_shapes=int((worlds < 0).sum()), unique_meshes=len(triangles),
                unique_mesh_triangles=int(triangles.sum()), instanced_mesh_triangles=int(np.dot(triangles, instances)),
                deformable_triangles=model.tri_count, light_count=ctx.light_count,
                lights_active=ctx._lights_active.numpy().tolist(), light_type=ctx._lights_type.numpy().tolist(),
                lights_cast_shadow=ctx._lights_cast_shadow.numpy().tolist(), textures=len(ctx._texture_data_source))


def blocks(call, device, repeats):
    call()  # JIT and allocator excluded
    sync(device)
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        sync(device)
        samples.append((perf_counter() - start) * 1000)
    return dict(samples=samples, mean=float(np.mean(samples)), sd=float(np.std(samples, ddof=1)),
                gpu=gpu_state(device))


def image_rows(packed, rows):
    pix = packed.numpy()[:rows] if rows == packed.shape[0] else packed[:rows].numpy()
    return np.ascontiguousarray(np.stack([((pix >> shift) & 255).astype(np.uint8) for shift in (0, 8, 16)], axis=-1))


def features(env, name, image):
    term_cfg, = [cfg for cfg in env.observation_manager._group_obs_term_cfgs["dino"] if hasattr(cfg.func, "_features")]
    term = term_cfg.func
    index = [c.name for c in term_cfg.params["sensor_cfgs"]].index(name)
    x = torch.from_numpy(image).to(env.device).permute(0, 3, 1, 2).float() / 255
    ids = torch.arange(len(x), device=env.device)
    with torch.random.fork_rng(devices=[torch.device(env.device)]):
        with torch.cuda.device(env.device):
            torch.cuda.manual_seed(100)
        if term.exposure:
            x = (x * term.gain[ids, index]).clamp(0, 1)
        if term.degradation:
            x = term.degradation.degrade(index, x, ids)
        x = ((x - term.mean) / term.std).to(torch.bfloat16)
        tokens = term._features(x)[:, term.model.num_prefix_tokens:].to(term.store_dtype)
    if term.encode == term.model.forward_features:
        raise RuntimeError("Task fell back to eager DINO")
    return tokens.float()


def difference(ref, other, ref_tokens, tokens):
    delta = np.abs(ref.astype(np.int16) - other.astype(np.int16))
    d = (1 - F.cosine_similarity(ref_tokens, tokens, dim=-1)).clamp_min(0).cpu().numpy()
    return dict(rgb_mean=float(delta.mean()), rgb_p99=float(np.percentile(delta, 99)), rgb_max=int(delta.max()),
                pixels_different=float(np.any(delta, axis=-1).mean()), token_cos_mean=float(d.mean()),
                token_cos_p99=float(np.percentile(d, 99)), token_cos_max=float(d.max()),
                tokens=len(d.ravel()))


def profile_view(env, name, args, save):
    cam = env.scene.sensors[name]
    rd, renderer = cam._render_data, cam._renderer
    sensor = renderer.newton_sensor
    ctx = sensor._render_context
    cfg = rd.render_config
    rays, poses = rd.camera_rays, rd.camera_transforms
    out = rd.outputs.color_image
    height, width, samples, _ = rays.shape
    assert samples == 1 and (height, width) == (128, 128)
    clear = SensorCamera.ClearData(clear_color=rd.clear_color)
    rows = min(args.image_rows, len(poses))
    report = dict(config=asdict(cfg), geometry=geometry(ctx), samples=samples, image_rows=rows, ms={}, differences={})
    save(report)

    def draw(rays=rays, poses=poses, cfg=cfg, **kw):
        sensor.update(renderer.backend.state_0, poses, rays, clear_data=clear, render_config=cfg, **kw)

    def measure(label, call):
        report["ms"][label] = blocks(call, args.device, args.repeats)
        print(f"{name} {label}: {report['ms'][label]['mean']:.3f} ms", flush=True)
        save(report)

    measure("stock", lambda: draw(color_image=out))
    original = image_rows(out, rows)
    original_tokens = features(env, name, original)

    def compare(label):
        new = image_rows(out, rows)
        report["differences"][label] = difference(original, new, original_tokens, features(env, name, new))
        save(report)

    for label, overrides in (
        ("no_shadows", dict(enable_shadows=False)), ("no_textures", dict(enable_textures=False)),
        ("no_shadows_no_textures", dict(enable_textures=False, enable_shadows=False)),
        ("view_priority", dict(render_order=SensorCamera.RenderOrder.VIEW_PRIORITY)),
        ("tile_8x4", dict(render_order=SensorCamera.RenderOrder.TILED, tile_width=8, tile_height=4)),
        ("tile_16x4", dict(render_order=SensorCamera.RenderOrder.TILED, tile_width=16, tile_height=4)),
        ("block_128", dict(block_dim=128)),
    ):
        variant = replace(cfg, **overrides)
        measure(label, lambda: draw(cfg=variant, color_image=out))
        compare(label)

    # The current policy step has already consumed its views. This fixed-state
    # diagnostic measures the render ceiling for that observed mask.
    term_cfg, = [cfg for cfg in env.observation_manager._group_obs_term_cfgs["dino"] if hasattr(cfg.func, "_features")]
    index = [c.name for c in term_cfg.params["sensor_cfgs"]].index(name)
    frozen = term_cfg.func.degradation.frozen[:, index].cpu().numpy()
    mapping = np.arange(len(frozen), dtype=np.int32)
    mapping[frozen] = int(SensorCamera.WorldRenderFlag.DISABLE_PRESERVE)
    indices = wp.array(mapping, device=args.device)
    report["frozen_views"] = int(frozen.sum())
    measure("frozen_preserve", lambda: draw(world_indices=indices, color_image=out))

    from src.render.mesh_bvh import mesh_bvh_renderer
    try:
        with mesh_bvh_renderer(env):
            measure("mesh_sah", lambda: draw(color_image=out))
            compare("mesh_sah")
    except (RuntimeError, KeyError, ValueError, AttributeError) as error:
        report["mesh_sah_error"] = repr(error)
        save(report)

    measure("closest_shape_only", lambda: draw(shape_index_image=out))
    measure("packed_write_only", lambda: wp.launch(write_zero, out.shape, [out], device=args.device))
    raw_rays = rays.numpy()
    half = wp.empty((len(poses), height // 2, width // 2), dtype=wp.uint32, device=args.device)
    def ray_slice(ys, xs):
        return wp.array(np.ascontiguousarray(raw_rays[ys, xs]), dtype=wp.vec3f, device=args.device)
    coarse = ray_slice(slice(None, None, 2), slice(None, None, 2))
    def coarse_expand():
        draw(rays=coarse, color_image=half)
        wp.launch(expand_nearest, out.shape, [half, out], device=args.device)
    measure("stride_2_nearest", coarse_expand)
    compare("stride_2_nearest")

    for y in range(2):
        for x in range(2):
            tile = ray_slice(slice(y * 64, (y + 1) * 64), slice(x * 64, (x + 1) * 64))
            measure(f"quadrant_{y}_{x}", lambda: draw(rays=tile, color_image=half))

    # Count on all worlds in chunks; reconstruct the stock directional-light predicate from normal and hit outputs.
    assert ctx.light_count == 1 and report["geometry"]["light_type"] == [1]
    direction = -ctx._lights_orientation.numpy()[0]
    direction /= np.linalg.norm(direction)
    texture_ids = ctx._shape_texture_ids.numpy()
    kinds = ctx._get_shape_render_type().numpy()
    report["counts"] = counts = Counter()
    hit_types = Counter()
    for lo in range(0, len(poses), 64):
        hi = min(lo + 64, len(poses))
        shape = (hi-lo, height, width)
        normal = wp.empty(shape, dtype=wp.vec3f, device=args.device)
        shape_id = wp.empty(shape, dtype=wp.uint32, device=args.device)
        ids = wp.array(np.arange(lo, hi, dtype=np.int32), device=args.device)
        draw(poses=poses[lo:hi], world_indices=ids, shape_index_image=shape_id, normal_image=normal)
        si = shape_id.numpy()
        hit = si != np.uint32(clear.clear_shape_index)
        valid = si[hit]
        counts["primary"] += int(hit.size)
        counts["miss"] += int(hit.size-len(valid))
        counts["shadow"] += int(((normal.numpy() @ direction > 0) & hit).sum()) if (
            cfg.enable_shadows and report["geometry"]["lights_cast_shadow"] == [True]
            and report["geometry"]["lights_active"] == [True]) else 0
        counts["texture_hits"] += int((texture_ids[valid] >= 0).sum())
        hist = np.bincount(kinds[valid])
        hit_types.update({GeoType(i).name: int(n) for i, n in enumerate(hist) if n})
    report["hit_types"] = dict(hit_types)
    measure("stock_end", lambda: draw(color_image=out))
    compare("stock_end")


def main():
    p = parser(__doc__)
    p.set_defaults(task=RGB)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--image-rows", type=int, default=64)
    args = p.parse_args()
    with task_env(args) as env, torch.inference_mode():
        u = env.unwrapped
        env.reset(seed=args.seed)
        generator = torch.Generator().manual_seed(123)
        for _ in range(args.warmup):
            act = 2 * torch.rand((args.num_envs, u.action_manager.total_action_dim), generator=generator) - 1
            env.step(act.to(args.device))
        report = dict(gpu=gpu_state(args.device), worlds=args.num_envs, warmup=args.warmup, views={})
        for name in ("side_camera", "wrist_camera"):
            def save(view):
                report["views"][name] = view
                (args.out / "result.json").write_text(json.dumps(report, indent=2, default=str))
            profile_view(u, name, args, save)


if __name__ == "__main__":
    main()
