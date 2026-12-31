# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Opt-in cheaper shadows: trace the shadow ray only for surfaces near the table.

"Near" is the receiving surface: a primary ray whose hit point has world z below the top of the table mat plus
:data:`HEIGHT` gets Newton's shadow test; a higher one is lit as if nothing occluded it. What casts is unchanged (every
shape can still shade a receiver), so the shadows of the peg, the gripper and the arm on the mat and the board stay,
and surfaces higher than the threshold (most of the arm, the gripper and a lifted peg) lose the shadows falling on
them. This changes the image.
"""

from __future__ import annotations

import numpy as np
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from unittest.mock import patch

import warp as wp
from newton._src.render import lighting
from newton._src.render.types import RenderConfig

HEIGHT = 0.03
"""Receivers up to this far [m] above the top of the table mat keep their shadows."""
TABLE_MAT = "env_0/Table/visuals/vention_mat"

_stock_lighting = lighting.create_compute_lighting_function


@dataclass(unsafe_hash=True)
class TableShadowConfig(RenderConfig):
    """A render config of its own class, so the renderer's kernel cache keeps it apart from the stock one."""

    shadow_below_z: float | None = None


def table_shadow_config(config: RenderConfig, below_z: float) -> TableShadowConfig:
    values = {f.name: getattr(config, f.name) for f in fields(RenderConfig) if f.init}
    return TableShadowConfig(**values, shadow_below_z=below_z)


def _lighting_factory(config, state, optix=None):
    """Newton's lighting, with the shadow ray traced only from hit points below ``config.shadow_below_z``."""
    zmax = getattr(config, "shadow_below_z", None)
    if zmax is None or not config.enable_shadows:
        return _stock_lighting(config, state, optix)
    with_shadow = _stock_lighting(config, state, optix)
    without = _stock_lighting(replace(config, enable_shadows=False, shadow_below_z=None), state, optix)

    @wp.func
    def split(
        world_index: wp.int32,
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.uint64,
        bvh_particles_group_roots: wp.array[wp.int32],
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.uint64],
        light_active: wp.bool,
        light_type: wp.int32,
        light_cast_shadow: wp.bool,
        light_position: wp.vec3f,
        light_orientation: wp.vec3f,
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        triangle_mesh_id: wp.uint64,
        triangle_mesh_group_roots: wp.array[wp.int32],
        normal: wp.vec3f,
        hit_point: wp.vec3f,
    ) -> wp.float32:
        if hit_point[2] < wp.static(zmax):
            return with_shadow(
                world_index,
                bvh_shapes_size,
                bvh_shapes_id,
                bvh_shapes_group_roots,
                bvh_particles_size,
                bvh_particles_id,
                bvh_particles_group_roots,
                shape_enabled,
                shape_types,
                shape_sizes,
                shape_transforms,
                shape_source_ptr,
                light_active,
                light_type,
                light_cast_shadow,
                light_position,
                light_orientation,
                particles_position,
                particles_radius,
                topology_particle_mask,
                triangle_mesh_id,
                triangle_mesh_group_roots,
                normal,
                hit_point,
            )
        return without(
            world_index,
            bvh_shapes_size,
            bvh_shapes_id,
            bvh_shapes_group_roots,
            bvh_particles_size,
            bvh_particles_id,
            bvh_particles_group_roots,
            shape_enabled,
            shape_types,
            shape_sizes,
            shape_transforms,
            shape_source_ptr,
            light_active,
            light_type,
            light_cast_shadow,
            light_position,
            light_orientation,
            particles_position,
            particles_radius,
            topology_particle_mask,
            triangle_mesh_id,
            triangle_mesh_group_roots,
            normal,
            hit_point,
        )

    return split


def table_top_z(model, body_q):
    """World z of the top of the table mat in world 0 (worlds are replicated side by side, same z)."""

    def rotate(q, v):  # q = x, y, z, w
        u, w = q[:3], q[3]
        return v + 2 * np.cross(u, np.cross(u, v) + w * v)

    labels = list(model.shape_label)
    s = next((i for i, lab in enumerate(labels) if lab.endswith(TABLE_MAT)), None)
    if s is None:
        raise ValueError(f"--shadows_near_table_only: no shape '{TABLE_MAT}' in the scene")
    tf = model.shape_transform.numpy()[s]
    v = rotate(tf[3:7], np.asarray(model.shape_source[s].vertices) * model.shape_scale.numpy()[s]) + tf[:3]
    body = int(model.shape_body.numpy()[s])
    if body >= 0:
        bq = body_q.numpy()[body]
        v = rotate(bq[3:7], v) + bq[:3]
    return float(v[:, 2].max())


@contextmanager
def shadows_near_table_only(env, cameras=("side_camera", "wrist_camera"), enabled: bool = True):
    """Render ``cameras`` with shadows only near the table for the duration of the scope."""
    if not enabled:
        print("SHADOWS_NEAR_TABLE_ONLY=false reason=not requested", flush=True)
        yield None
        return
    views = [env.scene.sensors[name] for name in cameras]
    backend = views[0]._renderer.backend
    below_z = table_top_z(backend.model, backend.state_0.body_q) + HEIGHT
    stock = [view._render_data.render_config for view in views]
    if not all(config.enable_shadows for config in stock):
        print("SHADOWS_NEAR_TABLE_ONLY=false reason=shadows are off", flush=True)
        yield None
        return
    with patch.object(lighting, "create_compute_lighting_function", _lighting_factory):
        try:
            for view, config in zip(views, stock):
                view._render_data.render_config = table_shadow_config(config, below_z)
                view._render_data.graph = None
            print(f"SHADOWS_NEAR_TABLE_ONLY=true receivers_below_world_z={below_z:.4f}", flush=True)
            yield below_z
        finally:
            for view, config in zip(views, stock):
                view._render_data.render_config = config
                view._render_data.graph = None
