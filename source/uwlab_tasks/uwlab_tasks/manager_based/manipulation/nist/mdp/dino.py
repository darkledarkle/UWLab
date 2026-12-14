# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen DINOv3 patch features of the camera images, computed inside the environment."""

from __future__ import annotations

import os
import torch
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

DINO_DIR = os.environ.get("UWLAB_DINO_DIR", os.path.expanduser("~/.cache/uwlab/dinov3"))
"""Folder holding one sub-folder per timm model tag, each with ``model.safetensors``."""


class dino_patch_features(ManagerTermBase):
    """Patch tokens of a frozen DINOv3 ViT for each camera, shape ``(num_envs, cameras, patches, features)``.

    Cameras follow ``sensor_cfgs`` order and patches are row-major. The class and register tokens are dropped: the
    policy pools the patch grid itself. The backbone never trains, so running it here keeps it out of the PPO update
    and stores features, not images, in the rollout.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        import timm

        tag = cfg.params.get("model") or "vit_small_patch16_dinov3.lvd1689m"
        weights = os.path.join(DINO_DIR, tag, "model.safetensors")
        model = timm.create_model(
            tag.split(".")[0], pretrained=True, num_classes=0, pretrained_cfg_overlay=dict(file=weights)
        )
        self.model = model.to(env.device, torch.bfloat16).eval().requires_grad_(False)
        shape = (1, 3, 1, 1)
        self.mean = torch.tensor(model.pretrained_cfg["mean"], device=env.device).view(shape)
        self.std = torch.tensor(model.pretrained_cfg["std"], device=env.device).view(shape)
        self.store_dtype = getattr(torch, cfg.params.get("store_dtype") or "float16")

    @torch.no_grad()
    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfgs: list[SceneEntityCfg],
        model: str | None = None,
        chunk: int = 1024,
        store_dtype: str | None = None,
    ) -> torch.Tensor:
        views = []
        for sensor_cfg in sensor_cfgs:
            rgb = env.scene.sensors[sensor_cfg.name].data.output["rgb"][..., :3]
            x = ((rgb.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std).to(torch.bfloat16)
            tokens = [self.model.forward_features(x[i : i + chunk]) for i in range(0, x.shape[0], chunk)]
            views.append(torch.cat(tokens)[:, self.model.num_prefix_tokens :])
        return torch.stack(views, dim=1).to(self.store_dtype)
