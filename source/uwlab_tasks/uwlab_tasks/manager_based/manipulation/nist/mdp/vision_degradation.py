# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-episode vision degradation: each environment runs one named config for the whole episode."""

from __future__ import annotations

import torch

from . import image_perturbations as ip

CONFIGS = (
    "clean",
    "intermittent_easy",
    "intermittent_medium",
    "intermittent_hard",
    "blur_noise_easy",
    "blur_noise_medium",
    "blur_noise_hard",
    "occlusion_easy",
    "occlusion_medium",
    "occlusion_hard",
)


class VisionDegradation:
    """State of the degradation each environment runs, for ``cameras`` cameras.

    Each disturbance type has the levels its cfg entry lists (``easy``, ``medium``, ``hard``).

    * ``blur_noise_*``: one blur width and noise level per episode, same for both cameras, fresh noise every frame.
    * ``occlusion_*``: one covered share per episode split at random between the cameras; the shapes stay put.
    * ``intermittent_*``: each camera alternates on its own between live stretches and frozen stretches that hold
      its last frame. The first frame of an episode is always live. With ``never_return_prob`` one camera freezes at
      a random time and stays frozen.

    ``camera_period`` (one value per camera, default all 1) renders a camera only every that many steps of an episode,
    in every config: on the other steps it counts as frozen, so its features and hand pose are held. Environments are
    spread over the period, and the first frame of an episode is always live. The intermittent schedules run as
    before; a camera is live only when both allow it, so it may return from a frozen stretch up to
    ``period - 1`` steps later.

    :meth:`reset` draws each environment's config by the cfg weights, unless a reset sampler chooses the configs
    with :meth:`assign`. From its first call on, every reset must follow an assignment for the same environments.
    """

    def __init__(self, cfg: dict, num_envs: int, cameras: int, device: str, step_dt: float, episode_s: float):
        self.cfg, self.n, self.cameras, self.device, self.dt = cfg, num_envs, cameras, device, step_dt
        self.episode_steps = int(round(episode_s / step_dt))
        period = cfg.get("camera_period") or [1] * cameras
        if len(period) != cameras or min(period) < 1:
            raise ValueError(f"camera_period needs one value of at least 1 per camera, not {period}")
        self.period = torch.tensor(period, device=device, dtype=torch.long)
        weights = [float(cfg.get("weights", {}).get(name, 0.0)) for name in CONFIGS]
        self.weights = torch.tensor(weights, device=device)
        z = lambda *shape, dtype=torch.float32: torch.zeros(num_envs, *shape, device=device, dtype=dtype)  # noqa: E731
        self.config = z(dtype=torch.long)
        # Configs chosen by the reset sampler for the next reset of each env, and which of them are still unused.
        self.assigned: torch.Tensor | None = None
        self.assigned_fresh = z(dtype=torch.bool)
        self.sigma_px, self.noise_std = z(), z()
        self.occlusion_share = z(cameras)
        self.occlusion_mask, self.occlusion_paint = None, None
        self.frozen_range, self.live_range = z(2), z(2)  # [steps]
        self.frozen = z(cameras, dtype=torch.bool)
        self.timer = z(cameras, dtype=torch.long)
        self.never_step = z(cameras, dtype=torch.long)
        self.step = z(dtype=torch.long)
        self.held: torch.Tensor | None = None
        self.snapshot: torch.Tensor | None = None
        self.reset(torch.arange(num_envs, device=device))

    def _uniform(self, bounds: tuple[float, float], count: int) -> torch.Tensor:
        return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(count, device=self.device)

    def _levels(self, kind: str, ids: torch.Tensor):
        """Each level the cfg lists for ``kind`` with the envs of ``ids`` that run it."""
        for level, level_cfg in self.cfg.get(kind, {}).items():
            yield level_cfg, ids[self.config[ids] == CONFIGS.index(f"{kind}_{level}")]

    def assign(self, ids: torch.Tensor, configs: torch.Tensor) -> None:
        """Set the config (an index into ``CONFIGS``) that the next :meth:`reset` of envs ``ids`` starts."""
        if (self.weights[configs] <= 0).any():
            raise ValueError("A reset sampler assigned a vision config whose weight is zero")
        if self.assigned is None:
            self.assigned = torch.zeros_like(self.config)
        self.assigned[ids] = configs
        self.assigned_fresh[ids] = True

    def reset(self, ids: torch.Tensor) -> None:
        k = ids.numel()
        if k == 0:
            return
        if self.assigned is None:
            self.config[ids] = torch.multinomial(self.weights, k, replacement=True)
        else:
            if not self.assigned_fresh[ids].all():
                raise RuntimeError("Vision degradation reset before the reset sampler chose this episode's config")
            self.config[ids] = self.assigned[ids]
            self.assigned_fresh[ids] = False
        self.step[ids] = 0
        self.frozen[ids] = False
        self.timer[ids] = 0
        self.sigma_px[ids] = 0.0
        self.noise_std[ids] = 0.0
        self.occlusion_share[ids] = 0.0
        self.frozen_range[ids] = 0.0
        self.live_range[ids] = 0.0
        self.never_step[ids] = self.episode_steps + 1
        for level_cfg, sel in self._levels("blur_noise", ids):
            self.sigma_px[sel] = self._uniform(level_cfg["sigma_px"], sel.numel())
            self.noise_std[sel] = self._uniform(level_cfg["noise_std"], sel.numel())
        for level_total, sel in self._levels("occlusion", ids):
            total = torch.full((sel.numel(),), float(level_total), device=self.device)
            self.occlusion_share[sel] = ip.split_occlusion(total, self.cameras)
        share = self.occlusion_share[ids].flatten()
        mask, paint = ip.occlusion_layout(share, **self.cfg.get("occlusion_shapes", {}))
        if self.occlusion_mask is None:
            self.occlusion_mask = torch.zeros(self.n, self.cameras, *mask.shape[1:], device=self.device, dtype=bool)
            self.occlusion_paint = torch.zeros(self.n, self.cameras, *paint.shape[1:], device=self.device)
        self.occlusion_mask[ids] = mask.unflatten(0, (k, self.cameras))
        self.occlusion_paint[ids] = paint.unflatten(0, (k, self.cameras))
        for level_cfg, sel in self._levels("intermittent", ids):
            for name, store in (("frozen_s", self.frozen_range), ("live_s", self.live_range)):
                store[sel] = torch.tensor(level_cfg[name], device=self.device) / self.dt
            lost = sel[torch.rand(sel.numel(), device=self.device) < level_cfg.get("never_return_prob", 0.0)]
            camera = torch.randint(0, self.cameras, (lost.numel(),), device=self.device)
            self.never_step[lost, camera] = torch.randint(1, self.episode_steps, (lost.numel(),), device=self.device)

    def degrade(self, camera: int, image: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Blur + noise and occlusion for one camera's ``(M, 3, H, W)`` images in [0, 1], rows being envs ``ids``."""
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        sel = (self.sigma_px[ids] > 0).nonzero(as_tuple=True)[0]
        if sel.numel():
            image = image.clone()
            image[sel] = ip.blur_and_noise(image[sel], self.sigma_px[ids[sel]], self.noise_std[ids[sel]])
        sel = (self.occlusion_share[ids, camera] > 0).nonzero(as_tuple=True)[0]
        if sel.numel():
            image = image.clone()
            image[sel] = ip.apply_occlusion(
                image[sel], self.occlusion_mask[ids[sel], camera], self.occlusion_paint[ids[sel], camera]
            )
        return image

    def store(self, camera: int, ids: torch.Tensor, features: torch.Tensor) -> None:
        """Keep the new features of one camera's live envs ``ids``; frozen envs keep what they had."""
        if self.held is None:
            self.held = features.new_zeros((self.n, self.cameras) + tuple(features.shape[1:]))
        self.held[ids, camera] = features

    def advance(self, pose: torch.Tensor) -> torch.Tensor:
        """Advance every camera's live/frozen schedule one step and return which are live, ``(N, cameras)`` bool.

        Only live cameras need new features this step. ``pose`` ``(N, D)`` is the hand pose now; :attr:`snapshot`
        keeps it per camera from the last live frame.
        """
        if self.snapshot is None:
            self.snapshot = pose[:, None].expand(-1, self.cameras, -1).clone()
        intermittent = self.frozen_range[:, 1] > 0
        first = self.step == 0
        self.timer -= 1
        due = (self.timer <= 0) & intermittent[:, None] & ~first[:, None]
        # The first frame is live; from the second step on the schedule runs, starting in a random phase.
        start = (self.step == 1)[:, None] & intermittent[:, None]
        frozen_mean, live_mean = self.frozen_range.mean(1), self.live_range.mean(1)
        start_frozen = (
            torch.rand(self.n, self.cameras, device=self.device)
            < (frozen_mean / (frozen_mean + live_mean).clamp_min(1e-6))[:, None]
        )
        self.frozen = torch.where(start, start_frozen, torch.where(due & ~start, ~self.frozen, self.frozen))
        bounds = torch.where(self.frozen[..., None], self.frozen_range[:, None], self.live_range[:, None])
        stretch = bounds[..., 0] + (bounds[..., 1] - bounds[..., 0]) * torch.rand(
            self.n, self.cameras, device=self.device
        )
        self.timer = torch.where(due | start, stretch.round().long().clamp_min(1), self.timer)
        self.frozen |= self.step[:, None] >= self.never_step
        self.frozen &= ~first[:, None]
        # A camera on a longer period is live on every period-th step (envs staggered) and on the first step.
        due = (torch.arange(self.n, device=self.device) + self.step)[:, None] % self.period == 0
        live = ~self.frozen & (due | first[:, None])
        self.snapshot = torch.where(live[..., None], pose[:, None], self.snapshot)
        self.step += 1
        return live
