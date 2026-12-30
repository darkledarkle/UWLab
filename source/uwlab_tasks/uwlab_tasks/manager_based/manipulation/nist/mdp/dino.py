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

from .vision_degradation import CONFIGS, VisionDegradation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

DINO_DIR = os.environ.get("UWLAB_DINO_DIR", os.path.expanduser("~/.cache/uwlab/dinov3"))
"""Folder holding one sub-folder per timm model tag, each with ``model.safetensors``."""

CONV_BACKENDS = {
    "cudnn": {},
    "triton": {"max_autotune_conv_backends": "TRITON"},
    "triton-gemm": {"max_autotune_conv_backends": "TRITON", "max_autotune_gemm_backends": "TRITON"},
}
"""Inductor options per ``conv_backend``. ``cudnn`` is the stock compile, where autotuning picks cuDNN or a generated
(Triton) kernel for the patch convolution from timings at the first batch it sees. cuDNN then searches its algorithms
again for every new batch size. ``triton`` allows only generated convolution kernels; ``triton-gemm`` does the same
for the linear layers."""


def compile_kwargs(mode: str, conv_backend: str = "cudnn") -> dict:
    """``torch.compile`` arguments for a compile mode and a ``CONV_BACKENDS`` name."""
    if conv_backend not in CONV_BACKENDS:
        raise ValueError(f"conv_backend must be one of {sorted(CONV_BACKENDS)}, not {conv_backend!r}")
    if not CONV_BACKENDS[conv_backend]:
        return {"mode": mode}
    # torch.compile takes a mode or options, not both. It turns a mode into these options itself, so pass them.
    return {"options": {**torch._inductor.list_mode_options(mode, True), **CONV_BACKENDS[conv_backend]}}


class dino_patch_features(ManagerTermBase):
    """Patch tokens of a frozen DINOv3 ViT for each camera, shape ``(num_envs, cameras, patches, features)``.

    Cameras follow ``sensor_cfgs`` order and patches are row-major. The class and register tokens are dropped: the
    policy pools the patch grid itself. The backbone never trains, so running it here keeps it out of the PPO update
    and stores features, not images, in the rollout.

    With ``degradation`` (see :class:`VisionDegradation`) images are blurred, noised and occluded before the
    backbone, and frozen cameras return the features of their last live frame.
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
        # torch.compile mode for the backbone, or None. Batch sizes vary (frozen cameras are skipped), hence dynamic.
        self.encode = self.model.forward_features
        mode = cfg.params.get("compile")
        conv_backend = cfg.params.get("conv_backend") or "cudnn"
        if mode:
            self.encode = torch.compile(self.model.forward_features, dynamic=True, **compile_kwargs(mode, conv_backend))
        print(
            f"DINO_COMPILE mode={mode} conv_backend={conv_backend if mode else 'cudnn'}"
            f" options={compile_kwargs(mode, conv_backend).get('options') if mode else None}"
            f" inductor_cache={os.environ.get('TORCHINDUCTOR_CACHE_DIR', 'default')}",
            flush=True,
        )
        shape = (1, 3, 1, 1)
        self.mean = torch.tensor(model.pretrained_cfg["mean"], device=env.device).view(shape)
        self.std = torch.tensor(model.pretrained_cfg["std"], device=env.device).view(shape)
        self.store_dtype = getattr(torch, cfg.params.get("store_dtype") or "bfloat16")
        self.exposure = cfg.params.get("exposure")  # {"gain": (low, high), "tint": float}, redrawn per episode
        self.gain = torch.ones(env.num_envs, len(cfg.params["sensor_cfgs"]), 3, 1, 1, device=env.device)
        self.degradation: VisionDegradation | None = None
        if cfg.params.get("degradation"):
            self.degradation = VisionDegradation(
                cfg.params["degradation"],
                env.num_envs,
                len(cfg.params["sensor_cfgs"]),
                env.device,
                env.step_dt,
                env.cfg.episode_length_s,
            )
            env.__dict__["_vision_degradation"] = self.degradation  # read by camera_snapshot_pose
            self.pose_cfg = cfg.params["pose_term"]
            self.pose_term = self.pose_cfg.func
            for value in self.pose_cfg.params.values():
                if isinstance(value, SceneEntityCfg):
                    value.resolve(env.scene)
        self.debug_images: list[torch.Tensor] | None = [] if cfg.params.get("keep_images") else None
        if cfg.params.get("fp16_accumulate"):
            # Opt-in and fragile (private Inductor internals); replaces ``self.encode`` or leaves it alone.
            from .dino_fp16 import COMPILE_MODE, install

            install(self, compile_options=compile_kwargs(COMPILE_MODE, conv_backend))

    def reset(self, env_ids=None) -> None:
        if self.exposure:
            rows = self.gain[slice(None) if env_ids is None else env_ids]
            low, high = self.exposure["gain"]
            gain = low + (high - low) * torch.rand(*rows.shape[:2], 1, 1, 1, device=rows.device)
            tint = self.exposure.get("tint", 0.0) * (2 * torch.rand_like(rows) - 1)
            self.gain[slice(None) if env_ids is None else env_ids] = gain + tint
        if self.degradation is not None:
            ids = torch.arange(self._env.num_envs, device=self._env.device)
            self.degradation.reset(ids if env_ids is None else ids[env_ids])

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        try:
            return self.encode(x)
        except Exception as error:  # compilation happens on the first call and needs a working compiler toolchain
            if self.encode == self.model.forward_features:
                raise
            print(f"DINO_COMPILE_FAILED torch.compile failed, running the backbone uncompiled: {error!r}", flush=True)
            self.encode = self.model.forward_features
            return self.encode(x)

    @torch.no_grad()
    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfgs: list[SceneEntityCfg],
        model: str | None = None,
        chunk: int = 1024,
        store_dtype: str | None = None,
        exposure: dict | None = None,
        degradation: dict | None = None,
        pose_term: ObservationTermCfg | None = None,
        fp16_accumulate: bool | None = None,
        keep_images: bool | None = None,
        compile: str | None = None,
        conv_backend: str | None = None,
    ) -> torch.Tensor:
        views = []
        if self.debug_images is not None:
            self.debug_images.clear()
        live = None
        if self.degradation is not None:
            live = self.degradation.advance(self.pose_term(env, **self.pose_cfg.params))
        for index, sensor_cfg in enumerate(sensor_cfgs):
            rgb = env.scene.sensors[sensor_cfg.name].data.output["rgb"][..., :3]
            # A frozen camera keeps its old features, so only live envs go through the degradations and DINO.
            ids = None
            if live is not None and self.debug_images is None:
                ids = live[:, index].nonzero(as_tuple=True)[0]
                if ids.numel() == 0:
                    continue  # every camera is frozen this step: nothing to encode
                rgb = rgb[ids]
            image = rgb.permute(0, 3, 1, 2).float() / 255.0
            if self.exposure:
                image = (image * (self.gain[:, index] if ids is None else self.gain[ids, index])).clamp(0.0, 1.0)
            if self.degradation is not None:
                image = self.degradation.degrade(index, image, ids)
            if self.debug_images is not None:
                self.debug_images.append(image)
            x = ((image - self.mean) / self.std).to(torch.bfloat16)
            tokens = [self._features(x[i : i + chunk]) for i in range(0, x.shape[0], chunk)]
            tokens = torch.cat(tokens)[:, self.model.num_prefix_tokens :].to(self.store_dtype)
            if self.degradation is None:
                views.append(tokens)
            else:
                rows = live[:, index].nonzero(as_tuple=True)[0]
                self.degradation.store(index, rows, tokens if ids is not None else tokens[rows])
        return torch.stack(views, dim=1) if self.degradation is None else self.degradation.held


def camera_snapshot_pose(env: ManagerBasedEnv) -> torch.Tensor:
    """Hand pose at the moment each camera's current frame was taken, ``(num_envs, cameras * pose_dim)``.

    Equal to the current pose while a camera is live. Must be computed after :class:`dino_patch_features` in the
    same step, so place its observation group after the feature group.
    """
    return env.__dict__["_vision_degradation"].snapshot.flatten(1)


def vision_config_one_hot(env: ManagerBasedEnv) -> torch.Tensor:
    """The vision config each environment runs this episode, one-hot over ``CONFIGS``: ``(num_envs, 10)`` float.

    Privileged: for the critic only. The config is drawn when :class:`dino_patch_features` resets, which the
    observation manager does before it computes the first observation of an episode, so the value is already that
    of the new episode on its first step. Configs left out of the weights keep their (always zero) column.
    """
    config = env.__dict__["_vision_degradation"].config
    return torch.nn.functional.one_hot(config, len(CONFIGS)).float()
