# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Colour randomization the Newton Warp renderer can show: solid colours on Newton's render shapes."""

from __future__ import annotations

import re
import torch
import warp as wp
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class randomize_newton_shape_colors(ManagerTermBase):
    """Give each surface one random solid colour per environment by writing Newton's ``model.shape_color``.

    ``surfaces`` maps a regular expression on the shape label below the environment root (e.g.
    ``"Table/visuals/vention_mat"``) to ``(dark_rgb, bright_rgb, tint)``. All shapes one pattern matches share a
    colour: a point drawn uniformly on the line from dark to bright, plus up to ``tint`` per channel, so a grey
    surface varies in brightness and only slightly in hue. USD material edits do not reach this renderer; the shape
    colours do.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from isaaclab_newton.physics import NewtonManager

        self.colors = wp.to_torch(NewtonManager.get_model().shape_color)
        self.groups = []  # (shape ids (num_envs, k), dark (3,), bright (3,), tint)
        patterns = [re.compile(pattern) for pattern in cfg.params["surfaces"]]
        ids = [[[] for _ in range(env.num_envs)] for _ in patterns]
        root = re.compile(r"/World/envs/env_(\d+)/(.*)")
        for shape, label in enumerate(NewtonManager.get_model().shape_label):  # one pass: labels grow with num_envs
            found = root.match(label or "")
            if found:
                for rows, pattern in zip(ids, patterns):
                    if pattern.match(found.group(2)):
                        rows[int(found.group(1))].append(shape)
        for rows, (pattern, (low, high, tint)) in zip(ids, cfg.params["surfaces"].items()):
            if not rows[0] or any(len(row) != len(rows[0]) for row in rows):
                raise ValueError(f"Colour pattern {pattern!r} matched no shapes or a different number per environment.")
            as_tensor = lambda value: torch.tensor(value, device=env.device, dtype=self.colors.dtype)  # noqa: E731
            self.groups.append((torch.tensor(rows, device=env.device), as_tensor(low), as_tensor(high), float(tint)))

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, surfaces: dict) -> None:
        ids = torch.arange(env.num_envs, device=env.device)
        if env_ids is not None:
            ids = ids[env_ids]
        for shapes, low, high, tint in self.groups:
            rand = lambda *shape: torch.rand(*shape, device=env.device, dtype=low.dtype)  # noqa: E731
            color = low + (high - low) * rand(ids.numel(), 1) + tint * (2 * rand(ids.numel(), 3) - 1)
            color = color.clamp(0.0, 1.0)
            self.colors[shapes[ids]] = color[:, None, :]
