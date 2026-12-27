# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-patch ray depth of the camera views, a cheap stand-in for the DINO patch features."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def ray_depth_patches(
    env: ManagerBasedEnv, sensor_cfgs: list[SceneEntityCfg], rays_per_patch: int = 4, max_depth: float = 2.0
) -> torch.Tensor:
    """First-hit ray distance in patches, shape ``(num_envs, cameras, patches, rays_per_patch ** 2)``.

    Each camera is a ``distance_to_camera`` image (hit distance along the ray, metres) of ``grid * rays_per_patch``
    pixels a side. Token ``(row, col)`` of the row-major ``grid x grid`` patch grid holds its
    ``rays_per_patch x rays_per_patch`` block of rays, row-major, so it covers the image region of the same
    patch of a ``grid * patch_size`` px picture from that camera. Cameras follow ``sensor_cfgs`` order. A miss, inf or
    nan reads ``max_depth``, and so does anything farther.
    """
    views = []
    for sensor_cfg in sensor_cfgs:
        depth = env.scene.sensors[sensor_cfg.name].data.output["distance_to_camera"][..., 0]
        num_envs, height, width = depth.shape
        grid = height // rays_per_patch
        # The renderer writes 0 for a ray that hits nothing.
        depth = torch.where(torch.isfinite(depth) & (depth > 0.0), depth, max_depth).clamp(max=max_depth)
        blocks = depth.reshape(num_envs, grid, rays_per_patch, width // rays_per_patch, rays_per_patch)
        views.append(blocks.permute(0, 1, 3, 2, 4).reshape(num_envs, -1, rays_per_patch**2))
    return torch.stack(views, dim=1)
