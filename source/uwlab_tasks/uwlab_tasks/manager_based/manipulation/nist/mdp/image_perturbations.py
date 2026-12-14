# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-environment image degradations for ``(N, 3, H, W)`` float images in [0, 1].

Every strength is a ``(N,)`` tensor, so each environment can run its own level; a strength of zero leaves that
environment's image unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def gaussian_blur(image: torch.Tensor, sigma_px: torch.Tensor, max_sigma_px: float = 12.0) -> torch.Tensor:
    """Blur each image with its own Gaussian width ``sigma_px`` [px]."""
    radius = int(3 * max_sigma_px)
    x = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-0.5 * (x[None] / sigma_px.clamp_min(1e-3)[:, None]) ** 2)
    kernel = kernel / kernel.sum(1, keepdim=True)  # (N, K); sigma -> 0 gives a one-tap kernel
    n, c, h, w = image.shape
    out = F.pad(image.reshape(1, n * c, h, w), (radius, radius, radius, radius), mode="replicate")
    k = kernel.repeat_interleave(c, 0)
    out = F.conv2d(out, k[:, None, None, :], groups=n * c)
    out = F.conv2d(out, k[:, None, :, None], groups=n * c)
    return out.reshape(n, c, h, w)


def gaussian_noise(image: torch.Tensor, std: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Add per-pixel Gaussian noise of standard deviation ``std`` (image range 0..1)."""
    noise = torch.randn(image.shape, device=image.device, dtype=image.dtype, generator=generator)
    return (image + noise * std[:, None, None, None]).clamp(0.0, 1.0)


def blur_and_noise(
    image: torch.Tensor, sigma_px: torch.Tensor, noise_std: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Blur, then add sensor noise: the combined "soft and grainy" degradation."""
    return gaussian_noise(gaussian_blur(image, sigma_px), noise_std, generator)


def occlude(
    image: torch.Tensor,
    area_fraction: torch.Tensor,
    generator: torch.Generator | None = None,
    num_rectangles: int = 3,
    mask_size: int = 56,
) -> torch.Tensor:
    """Cover exactly ``area_fraction`` of each image with a random blocky shape of one random flat colour.

    The shape is the union of ``num_rectangles`` rectangles with random centres, sizes, aspect ratios and
    rotations, grown or shrunk together until it covers the requested share. The mask is built at ``mask_size``
    and upsampled, so its edges fall on a coarse grid.
    """
    n, _, h, w = image.shape
    dev, dt = image.device, image.dtype
    rand = lambda *shape: torch.rand(*shape, device=dev, dtype=dt, generator=generator)  # noqa: E731
    k = num_rectangles
    centre = rand(n, k, 2)
    half = 0.5 * (0.3 + 0.7 * rand(n, k, 1)) * torch.cat([a := 0.4 + 1.2 * rand(n, k, 1), 1.6 - a], dim=-1)
    angle = rand(n, k) * torch.pi
    grid = (torch.arange(mask_size, device=dev, dtype=dt) + 0.5) / mask_size
    xy = torch.stack(torch.meshgrid(grid, grid, indexing="xy"), dim=-1).reshape(1, 1, -1, 2) - centre[:, :, None]
    cos, sin = angle.cos()[..., None], angle.sin()[..., None]
    u = (xy[..., 0] * cos + xy[..., 1] * sin).abs() / half[..., :1]
    v = (-xy[..., 0] * sin + xy[..., 1] * cos).abs() / half[..., 1:]
    # Smallest common scale at which some rectangle reaches the pixel; thresholding it grows the whole shape.
    score = torch.maximum(u, v).amin(dim=1)
    count = (area_fraction.clamp(0, 1) * score.shape[1]).round().long()
    cutoff = torch.cat([score.new_zeros(n, 1), score.sort(dim=1).values], dim=1).gather(1, count[:, None])
    mask = (score <= cutoff).reshape(n, 1, mask_size, mask_size) & (count > 0)[:, None, None, None]
    mask = F.interpolate(mask.to(dt), size=(h, w), mode="nearest") > 0.5
    return torch.where(mask, rand(n, 3)[:, :, None, None], image)
