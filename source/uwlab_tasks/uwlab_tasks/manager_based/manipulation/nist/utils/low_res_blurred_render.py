# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Second Newton Warp camera pass for the heavily blurred vision configs."""

import copy

import torch
import torch.nn.functional as F
import warp as wp
from isaaclab_newton.renderers.newton_warp_renderer import _update_camera_rays

from ..mdp.vision_degradation import CONFIGS

# DINO patch-token cosine vs 128 px on 448 frames/camera. At 64 px medium-low mean/p1 was
# .998/.993 side and .997/.989 wrist, with hard better. Easy-low was .982/.946 side.
BLUR_RENDER_PX = {"easy": 128, "medium": 64, "hard": 64}


class LowResBlurredRender:
    def __init__(self, sensor, degradation):
        self.sensor = sensor
        self.config = degradation.config
        self.stock = sensor._render_data
        sizes = [BLUR_RENDER_PX.get(name.removeprefix("blur_noise_"), 128) for name in CONFIGS]
        (self.size,) = set(sizes) - {self.stock.width}
        self.eligible = torch.tensor([s == self.size for s in sizes], device=self.config.device)
        self.data = None

    def selected(self):
        return self.eligible[self.config]

    def _make_data(self):
        data = copy.copy(self.stock)
        data.graph = None
        data.width = data.height = self.size
        data.outputs = data.CameraOutputs()
        data.outputs.color_image = wp.empty((data.view_count, self.size, self.size), dtype=wp.uint32, device=data.device)
        # Newton shares a ray field across worlds. Avoid a public sensor read inside the partial draw.
        intrinsic = self.sensor._data.intrinsic_matrices.torch[:1].clone()
        intrinsic[:, :2] *= self.size / self.stock.width
        data.camera_rays = wp.empty((self.size, self.size, 1, 2), dtype=wp.vec3f, device=data.device)
        wp.launch(
            _update_camera_rays, (self.size, self.size),
            [wp.from_torch(intrinsic, dtype=wp.mat33f), data.camera_rays], device=data.device,
        )
        return data

    def draw(self, draw, rows):
        if self.data is None:
            self.data = self._make_data()
        draw(self.data)

        def rgba(data):
            return wp.to_torch(data.outputs.color_image).view(torch.uint8).reshape(-1, data.height, data.width, 4)

        small = rgba(self.data)[rows].permute(0, 3, 1, 2).float()
        large = F.interpolate(small, (self.stock.height, self.stock.width), mode="bilinear", align_corners=False)
        rgba(self.stock)[rows] = large.round().byte().permute(0, 2, 3, 1)
