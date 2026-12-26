"""Count candidate shape and mesh tests for sampled primary rays; validate against Newton's shape-ID pass."""
from collections import Counter
import json
import re

import numpy as np
import torch
import warp as wp
from newton import GeoType
from newton._src.geometry import raycast
from newton._src.geometry.bvh import BVH_SHAPE_INACTIVE
from newton._src.render import raytrace, tiling
from newton._src.render.types import MeshData
from newton.sensors import SensorCamera

from common import RGB, gpu_state, parser, task_env
from render_attribution import blocks


@wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": True})
def count_primary(
    poses: wp.array[wp.transformf],
    rays: wp.array4d[wp.vec3f],
    worlds: wp.array[int],
    far: float,
    bvh: wp.uint64,
    roots: wp.array[int],
    leaves: wp.array[wp.uint32],
    types: wp.array[int],
    scales: wp.array[wp.vec3f],
    transforms: wp.array[wp.transformf],
    ptrs: wp.array[wp.uint64],
    mesh_indices: wp.array[int],
    mesh_data: wp.array[MeshData],
    work: wp.array2d[int],
    selected: wp.array3d[wp.uint32],
    candidates: wp.array3d[wp.vec2i],
):
    # Use the stock 8x8 tile order and block size. Roots include the world and
    # the common ground. Count each narrow-phase dispatch before it updates t.
    sample, y, x = tiling.tid_to_coord_tiled(wp.tid(), rays.shape[1], rays.shape[0], 8, 8)
    world = worlds[sample]
    eye = wp.transform_point(poses[world], rays[y, x, 0, 0])
    direction = wp.transform_vector(poses[world], rays[y, x, 0, 1])
    t = far
    winner = wp.uint32(0xffffffff)
    tried = int(0)
    mesh_tries = int(0)
    for i in range(int(2)):
        root = raytrace.get_group_roots(roots, world, i)
        if root < 0:
            continue
        q = wp.bvh_query_ray(bvh, eye, direction, root)
        leaf = int(0)
        while wp.bvh_query_next(q, leaf, t):
            si = leaves[leaf]
            if si == BVH_SHAPE_INACTIVE:
                continue
            tried += 1
            ty = types[si]
            dist = float(-1)
            if ty == GeoType.MESH:
                mesh_tries += 1
                dist, normal, u, v, face = raytrace._ray_intersect_mesh_smooth(
                    transforms[si], scales[si], eye, direction, ptrs[si],
                    mesh_indices[si], mesh_data, True, t)
            else:
                dist, _normal = raycast.ray_intersect_shape(
                    transforms[si], scales[si], ty, eye, direction, True)
            wp.atomic_add(work, si, 0, 1)
            if dist >= 0.0 and dist < t:
                t = dist
                winner = si
                wp.atomic_add(work, si, 1, 1)
    selected[sample, y, x] = winner
    candidates[sample, y, x] = wp.vec2i(tried, mesh_tries)


def profile(env, name, world_ids, device):
    camera = env.scene.sensors[name]
    renderer = camera._renderer
    rd = camera._render_data
    sensor = renderer.newton_sensor
    ctx = sensor._render_context
    model = ctx.model
    cfg = rd.render_config
    assert cfg.enable_global_world and cfg.enable_backface_culling and cfg.anti_aliasing == 0
    assert cfg.render_order == SensorCamera.RenderOrder.TILED and (cfg.tile_width, cfg.tile_height) == (8, 8)
    assert not model.tri_count and not model.particle_count
    kinds = ctx._get_shape_render_type().numpy()
    active = model._bvh_shape_active_leaves.numpy()[:model.bvh_shape_count_enabled]
    assert set(np.unique(kinds[active])) <= {int(GeoType.MESH), int(GeoType.BOX)}
    h, w = rd.camera_rays.shape[:2]
    sample_shape = (len(world_ids), h, w)
    clear = SensorCamera.ClearData(clear_color=rd.clear_color)
    # Keep identical primary intersections and normals to stock, but request
    # normals only so the compile-time output switches omit albedo and shading.
    normals_full = wp.empty((len(rd.camera_transforms), h, w), dtype=wp.vec3f, device=device)
    def full(**outputs):
        sensor.update(renderer.backend.state_0, rd.camera_transforms, rd.camera_rays,
                      clear_data=clear, render_config=cfg, **outputs)
    rgb_ms = blocks(lambda: full(color_image=rd.outputs.color_image), device, 3)
    normal_ms = blocks(lambda: full(normal_image=normals_full), device, 3)
    del normals_full
    ids = wp.array(world_ids, device=device)
    selected = wp.empty(sample_shape, dtype=wp.uint32, device=device)
    pixel_work = wp.empty(sample_shape, dtype=wp.vec2i, device=device)
    shape_work = wp.zeros((model.shape_count, 2), dtype=wp.int32, device=device)
    wp.launch(count_primary, dim=int(np.prod(sample_shape)), device=device, block_dim=cfg.block_dim, inputs=[
        rd.camera_transforms, rd.camera_rays, ids, cfg.max_distance, model.bvh_shapes.id, model.bvh_shapes_group_roots,
        model._bvh_shape_active_leaves, ctx._get_shape_render_type(), model.shape_scale,
        model.bvh_shape_world_transforms, model.shape_source_ptr, ctx._shape_mesh_data_ids, ctx._mesh_data,
        shape_work, selected, pixel_work])
    expected = wp.empty_like(selected)
    sampled_poses = wp.array(rd.camera_transforms.numpy()[world_ids], dtype=wp.transformf, device=device)
    sensor.update(renderer.backend.state_0, sampled_poses, rd.camera_rays, shape_index_image=expected, color_image=wp.empty_like(expected),
                  world_indices=ids, clear_data=clear, render_config=cfg)
    hits = selected.numpy()
    ref = expected.numpy()
    mismatches = int((ref != hits).sum())
    actual = pixel_work.numpy()
    work = shape_work.numpy()
    valid = hits[hits != np.uint32(0xffffffff)].astype(int)
    best = np.bincount(valid, minlength=len(work))
    tested, shortened, won = Counter(), Counter(), Counter()
    for i in np.flatnonzero(work[:, 0]):
        label = re.sub(r"/env_\d+(?=/|$)", "/env_*", model.shape_label[i])
        tested[label] += int(work[i, 0])
        shortened[label] += int(work[i, 1])
        won[label] += int(best[i])
    def summarize(region):
        flat = region.reshape(-1, 2)
        return dict(pixels=len(flat), tlas_candidates=int(flat[:, 0].sum()), mesh_queries=int(flat[:, 1].sum()),
                    candidates_per_pixel=float(flat[:, 0].mean()), meshes_per_pixel=float(flat[:, 1].mean()),
                    mesh_queries_p99=float(np.percentile(flat[:, 1], 99)), mesh_queries_max=int(flat[:, 1].max()))
    return dict(pixels=hits.size, mismatched_stock_shape_ids=mismatches, stock_ms=rgb_ms, normal_only_ms=normal_ms,
                whole=summarize(actual),
                quadrants=[[summarize(actual[:, y:y+h//2, x:x+w//2]) for x in (0, w//2)] for y in (0, h//2)],
                shape_work=[dict(shape=k, candidate_tests=v, closer_hits=shortened[k], final_hits=won[k])
                            for k, v in tested.most_common()])


def main():
    p = parser(__doc__)
    p.set_defaults(task=RGB)
    p.add_argument("--sample-worlds", type=int, default=128)
    p.add_argument("--warmup", type=int, default=6)
    args = p.parse_args()
    samples = np.linspace(0, args.num_envs-1, args.sample_worlds, dtype=np.int32)
    with task_env(args) as env, torch.inference_mode():
        u = env.unwrapped
        env.reset(seed=args.seed)
        gen = torch.Generator().manual_seed(123)
        for _ in range(args.warmup):
            env.step((torch.rand((args.num_envs, u.action_manager.total_action_dim), generator=gen)*2 - 1).to(args.device))
        result = dict(gpu=gpu_state(args.device), worlds=args.num_envs, warmup=args.warmup,
                      sampled_worlds=samples.tolist(), views={})
        for name in ("side_camera", "wrist_camera"):
            result["views"][name] = profile(u, name, samples, args.device)
            (args.out / "result.json").write_text(json.dumps(result, indent=2))
            print(name, result["views"][name]["whole"], flush=True)
            if result["views"][name]["mismatched_stock_shape_ids"]:
                # A shape-only stock specialization can differ from the color
                # kernel on coincident faces. Report the observed disagreement.
                print("Shape-ID check differences:", result["views"][name]["mismatched_stock_shape_ids"], flush=True)


if __name__ == "__main__":
    main()
