"""Diagnostic: replace only the renderer's per-mesh BVHs on the rigid RGB scene."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import warp as wp


class RenderModel:
    """Read the live Newton model, overriding the table used for mesh ray queries."""

    def __init__(self, model, constructor):
        if model._has_variant_rows or model.particle_count or model.tri_count:
            raise ValueError("Mesh-BVH diagnostic requires rigid geometry without variant rows")
        self._model = model
        enabled = model.bvh_shape_enabled.numpy()[:model.bvh_shape_count_enabled]
        pointers = model.shape_source_ptr.numpy()
        visible = set(np.unique(pointers[enabled]).tolist()) - {0}
        stock = {m.id: m for m in model._mesh_keep_alive}
        if missing := visible - stock.keys():
            raise ValueError(f"Visible sources include {len(missing)} unrecognized mesh IDs")
        self.meshes = [
            wp.Mesh(points=stock[mid].points, indices=stock[mid].indices, bvh_constructor=constructor)
            for mid in sorted(visible)
        ]
        keys, inverse = np.unique(pointers, return_inverse=True)
        remapped = dict(zip(sorted(visible), (mesh.id for mesh in self.meshes), strict=True))
        ids = np.array([remapped.get(int(mid), mid) for mid in keys], dtype=np.uint64)
        self.shape_source_ptr = wp.array(ids[inverse], dtype=wp.uint64, device=model.device)

    def __getattr__(self, key):
        return getattr(self._model, key)


@contextmanager
def mesh_bvh_renderer(env, constructor="sah"):
    """Install render-only mesh IDs and invalidate all participating camera graphs."""
    cameras = [env.scene.sensors[name] for name in ("side_camera", "wrist_camera")]
    contexts = {camera._renderer.newton_sensor._render_context for camera in cameras}
    with ExitStack() as stack:
        models = {}
        for context in contexts:
            model = context.model
            if id(model) not in models:
                models[id(model)] = RenderModel(model, constructor)
            stack.enter_context(patch.object(context, "_model", models[id(model)]))
        for camera in cameras:
            stack.enter_context(patch.object(camera._render_data, "graph", None))
        try:
            yield
        finally:
            # A queued graph may still dereference the replaced mesh IDs.
            for model in models.values():
                wp.synchronize_device(model.device)
