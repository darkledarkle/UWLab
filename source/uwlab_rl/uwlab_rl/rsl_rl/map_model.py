# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Attention pooling of frozen patch features (MAP) into a small transformer policy for rsl_rl PPO."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import HiddenState


class AttentionPool(nn.Module):
    """Learned queries cross-attend over one camera's patch grid and return ``queries`` tokens of ``width``.

    The queries decide which patches matter; the frozen features are used as keys and values at their own size.
    """

    def __init__(self, features: int, width: int, heads: int, queries: int, ff_dim: int) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, queries, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, kdim=features, vdim=features, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ff_dim), nn.GELU(), nn.Linear(ff_dim, width))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        query = self.queries.expand(patches.shape[0], -1, -1)
        pooled = self.attn(query, patches, patches, need_weights=False)[0]
        return pooled + self.ff(pooled)


class MAPModel(MLPModel):
    """Policy over patch-feature groups ``(batch, cameras, patches, features)`` and flat state groups.

    Each camera is pooled to ``num_queries`` tokens by one shared :class:`AttentionPool` and tagged with a learned
    camera embedding. The flat groups are normalized, concatenated and projected to one state token. A transformer
    mixes the tokens and the readout token feeds the MLP head.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (64,),
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict | None = None,
        visual_groups: tuple[str, ...] | list[str] = ("dino",),
        d_model: int = 64,
        num_queries: int = 4,
        num_heads: int = 4,
        num_layers: int = 3,
        ff_dim: int = 256,
    ) -> None:
        self.visual_groups = [g for g in obs_groups[obs_set] if g in visual_groups]
        if not self.visual_groups:
            raise ValueError(f"None of the visual groups {list(visual_groups)} is in {obs_groups[obs_set]}.")
        shapes = [tuple(obs[g].shape[1:]) for g in self.visual_groups]
        if any(len(s) != 3 for s in shapes) or len({s[-1] for s in shapes}) != 1:
            raise ValueError(f"Visual groups must be (batch, cameras, patches, features) of one width: {shapes}")
        self.d_model = d_model
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )
        cameras = sum(s[0] for s in shapes)
        self.pool = AttentionPool(shapes[0][-1], d_model, num_heads, num_queries, ff_dim)
        self.camera_embedding = nn.Parameter(torch.randn(cameras, 1, d_model) * 0.02)
        self.state_token = nn.Linear(self.obs_dim, d_model)
        self.readout_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, ff_dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        """The parent normalizes and concatenates the flat groups only."""
        flat = [g for g in obs_groups[obs_set] if g not in self.visual_groups]
        return flat, sum(int(obs[g].shape[-1]) for g in flat)

    def _get_latent_dim(self) -> int:
        return self.d_model

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        state = self.state_token(super().get_latent(obs, masks, hidden_state)).unsqueeze(1)
        patches = torch.cat([obs[g] for g in self.visual_groups], dim=1).float()
        batch, cameras = patches.shape[:2]
        pooled = self.pool(patches.flatten(0, 1)).unflatten(0, (batch, cameras)) + self.camera_embedding
        tokens = torch.cat([self.readout_token.expand(batch, -1, -1), state, pooled.flatten(1, 2)], dim=1)
        return self.norm(self.transformer(tokens))[:, 0]
