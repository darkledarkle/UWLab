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


def gaussian_blur(image: torch.Tensor, sigma_px: torch.Tensor, max_sigma_px: float = 14.0) -> torch.Tensor:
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


def split_occlusion(
    total: torch.Tensor, cameras: int = 2, max_share: float = 0.9, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Split each environment's occlusion budget ``total`` between two cameras at random.

    Returns ``(N, 2)`` covered shares that sum to ``total`` (itself capped at ``2 * max_share``), each at most
    ``max_share``: one draw leaves the side view nearly clear and hides the wrist view, the next the reverse.
    """
    if cameras != 2:
        raise NotImplementedError("The occlusion budget is split between exactly two cameras.")
    total = total.clamp(0.0, 2 * max_share)
    low, high = (total - max_share).clamp_min(0.0), total.clamp(max=max_share)
    first = low + (high - low) * torch.rand(total.shape, device=total.device, dtype=total.dtype, generator=generator)
    return torch.stack([first, total - first], dim=-1)


def occlusion_layout(
    area_fraction: torch.Tensor,
    generator: torch.Generator | None = None,
    max_shapes: int = 32,
    shape_area_range: tuple[float, float] = (0.20, 0.50),
    min_shape_area: float = 0.01,
    mask_size: int = 56,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random circles and rectangles, each its own flat colour, added until ``area_fraction`` is covered.

    Returns the covered mask ``(N, mask_size, mask_size)`` and its colours ``(N, 3, mask_size, mask_size)``, to be
    kept for an episode and pasted on every frame with :func:`apply_occlusion`.

    Each new shape is a circle or a rotated rectangle (even odds) of random size and position, no larger than the
    area still missing, so coverage approaches the target from below. Overlaps and parts outside the frame add less
    than their area, which is why several shapes are needed. Filling stops once less than ``min_shape_area`` is
    missing, so coverage can end up to that much short and no specks are added.
    """
    n, dev, dt = area_fraction.shape[0], area_fraction.device, area_fraction.dtype
    rand = lambda *shape: torch.rand(*shape, device=dev, dtype=dt, generator=generator)  # noqa: E731
    grid = (torch.arange(mask_size, device=dev, dtype=dt) + 0.5) / mask_size
    gx, gy = grid[None, None, :], grid[None, :, None]
    target = area_fraction.clamp(0, 1)
    owner = torch.full((n, mask_size, mask_size), -1, device=dev, dtype=torch.long)
    lo, hi = shape_area_range
    for index in range(max_shapes):
        missing = target - (owner >= 0).to(dt).mean(dim=(1, 2))
        area = torch.minimum(lo + (hi - lo) * rand(n), missing).clamp_min(0)
        x, y = gx - rand(n)[:, None, None], gy - rand(n)[:, None, None]
        circle = (x**2 + y**2) < (area / torch.pi)[:, None, None]
        aspect, angle = 0.4 * 6.25 ** rand(n), rand(n) * torch.pi
        half_w, half_h = 0.5 * (area * aspect).sqrt(), 0.5 * (area / aspect).sqrt()
        cos, sin = angle.cos()[:, None, None], angle.sin()[:, None, None]
        rectangle = ((x * cos + y * sin).abs() < half_w[:, None, None]) & (
            (-x * sin + y * cos).abs() < half_h[:, None, None]
        )
        shape = torch.where((rand(n) < 0.5)[:, None, None], circle, rectangle) & (missing >= min_shape_area)[:, None, None]
        owner = torch.where(shape & (owner < 0), index, owner)
    colours = rand(n, max_shapes, 3)
    paint = colours.gather(1, owner.clamp_min(0).reshape(n, -1, 1).expand(-1, -1, 3))
    return owner >= 0, paint.reshape(n, mask_size, mask_size, 3).permute(0, 3, 1, 2)


def occlusion_covered(mask: torch.Tensor, size) -> torch.Tensor:
    """Pixels replaced by occlusion paint, in render coordinates."""
    return F.interpolate(mask[:, None].float(), size=size, mode="nearest") > 0.5


def apply_occlusion(image: torch.Tensor, mask: torch.Tensor, paint: torch.Tensor) -> torch.Tensor:
    """Paste an :func:`occlusion_layout` onto ``(N, 3, H, W)`` images."""
    size = image.shape[-2:]
    covered = occlusion_covered(mask, size)
    return torch.where(covered, F.interpolate(paint.to(image.dtype), size=size, mode="nearest"), image)


def occlude(image: torch.Tensor, area_fraction: torch.Tensor, generator: torch.Generator | None = None, **layout):
    """Draw a fresh :func:`occlusion_layout` and paste it on ``image``."""
    return apply_occlusion(image, *occlusion_layout(area_fraction, generator, **layout))
