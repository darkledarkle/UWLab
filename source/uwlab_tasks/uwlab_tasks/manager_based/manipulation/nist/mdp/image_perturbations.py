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


def occlude(
    image: torch.Tensor,
    area_fraction: torch.Tensor,
    generator: torch.Generator | None = None,
    aspect_range: tuple[float, float] = (0.5, 2.0),
) -> torch.Tensor:
    """Cover one random rectangle of ``area_fraction`` of each image with a random flat colour."""
    n, _, h, w = image.shape
    rand = lambda *shape: torch.rand(*shape, device=image.device, dtype=image.dtype, generator=generator)  # noqa: E731
    lo, hi = aspect_range
    aspect = lo * (hi / lo) ** rand(n)
    half_w = (0.5 * (area_fraction * aspect).sqrt()).clamp(max=0.5)
    half_h = (0.5 * area_fraction / (2 * half_w).clamp_min(1e-6)).clamp(max=0.5)
    cx = half_w + rand(n) * (1 - 2 * half_w)
    cy = half_h + rand(n) * (1 - 2 * half_h)
    ys = (torch.arange(h, device=image.device, dtype=image.dtype) + 0.5) / h
    xs = (torch.arange(w, device=image.device, dtype=image.dtype) + 0.5) / w
    inside = ((ys[None, :, None] - cy[:, None, None]).abs() < half_h[:, None, None]) & (
        (xs[None, None, :] - cx[:, None, None]).abs() < half_w[:, None, None]
    )
    return torch.where(inside[:, None], rand(n, 3)[:, :, None, None], image)
