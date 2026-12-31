# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Skip Newton primary rays where the DINO term will replace the pixel with occlusion paint."""

from __future__ import annotations

import inspect
import linecache
from contextlib import contextmanager
from functools import cache
from unittest.mock import patch

import torch
import warp as wp
from newton._src.render import render, render_context

from ..mdp.image_perturbations import occlusion_covered


@cache
def _masked_factory():
    # Newton specializes the megakernel in this factory. Keep its shading code and options, including the
    # table-shadow lighting factory. Give Warp a source file it can inspect when compiling its nested kernel.
    source = inspect.getsource(render.create_kernel)
    anchor = "        out_index = view_index * pixels_per_view + py * img_width + px\n"
    if source.count(anchor) != 1:
        raise RuntimeError("Newton render kernel changed: cannot locate its pixel index")
    source = source.replace(anchor, anchor + "        if out_color[out_index] == wp.uint32(1):\n            return\n")
    filename = "<newton-occluded-rays>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    namespace = dict(vars(render))
    exec(compile(source, filename, "exec"), namespace)
    return namespace["create_kernel"]


class OccludedRays:
    """Per-camera masked kernel cache and rows to restamp after an episode reset."""

    def __init__(self, degradation):
        self.degradation = degradation
        self.kernels = {}
        self.reset_rows = []

    def reset(self, ids):
        self.reset_rows.append(ids.clone())

    @contextmanager
    def draw(self, camera):
        data = camera.data
        color = wp.to_torch(data.outputs.color_image).view(torch.int32)
        mask = self.degradation.occlusion_mask[:, camera.column]
        # A hit or the opaque clear colour has alpha 255. Stamp the current mask, including its zeros, so resets
        # cannot leave old marks. Camera data is completed by a stock full draw when read outside the DINO term.
        if camera.pending is None:
            color.copy_(occlusion_covered(mask, color.shape[-2:])[:, 0])
        elif self.reset_rows:
            rows = self.reset_rows[0] if len(self.reset_rows) == 1 else torch.cat(self.reset_rows).unique()
            color[rows] = occlusion_covered(mask[rows], color.shape[-2:])[:, 0].to(color.dtype)
        self.reset_rows.clear()
        context = camera.sensor._renderer.newton_sensor._render_context
        with patch.object(context, "_kernel_cache", self.kernels), patch.object(
            render_context, "create_kernel", _masked_factory()
        ):
            yield
