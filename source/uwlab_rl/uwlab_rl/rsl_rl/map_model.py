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
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.utils import resolve_nn_activation


class AttentionPool(nn.Module):
    """Learned queries cross-attend over one camera's patch grid and return ``queries`` tokens of ``width``.

    The patch features are first projected to ``width`` in their stored half precision, so a large PPO minibatch is
    never copied to float32 at the features' full size; the queries then decide which patches matter.
    """

    def __init__(self, features: int, width: int, heads: int, queries: int, ff_dim: int) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, queries, width) * 0.02)
        self.embed = nn.Linear(features, width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ff_dim), nn.GELU(), nn.Linear(ff_dim, width))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        with torch.autocast(patches.device.type, dtype=torch.bfloat16):
            patches = self.embed(patches)
        patches = patches.float()
        query = self.queries.expand(patches.shape[0], -1, -1)
        pooled = self.attn(query, patches, patches, need_weights=False)[0]
        return pooled + self.ff(pooled)


DEFAULT_CONV_LAYERS = {
    # history length -> ((kernel, stride), ...); all leave 3 time positions before the flatten
    16: ((4, 2), (3, 1), (3, 1)),
    32: ((8, 4), (3, 1), (3, 1)),
    48: ((8, 4), (3, 2), (3, 1)),
}


class HistoryEncoder(nn.Module):
    """Temporal convolution over a ``(N, H, C)`` sequence (oldest first), returning ``(N, latent_dim)``."""

    def __init__(self, channels: int, history: int, conv_layers, width: int, latent_dim: int) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(channels, width), nn.ELU())
        convs: list[nn.Module] = []
        length = history
        for kernel, stride in conv_layers:
            convs += [nn.Conv1d(width, width, kernel_size=kernel, stride=stride), nn.ELU()]
            length = (length - kernel) // stride + 1
        if length < 1:
            raise ValueError(f"conv_layers {conv_layers} reduce a history of {history} below one sample.")
        self.convs = nn.Sequential(*convs)
        self.head = nn.Linear(width * length, latent_dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return self.head(self.convs(self.embed(sequence).transpose(1, 2)).flatten(1))


class MAPModel(MLPModel):
    """Policy over patch-feature groups ``(batch, cameras, patches, features)`` and flat state groups.

    Each camera is pooled to ``num_queries`` tokens by one shared :class:`AttentionPool` and tagged with a learned
    camera embedding. The other groups are normalized and projected to one state token, using the newest step of
    any group that carries a history ``(batch, steps, channels)``, oldest first. The history groups also feed a
    temporal convolution that gives a second token; groups without a history stay out of that memory. A transformer
    mixes the tokens and the readout token feeds the MLP head.

    With ``latent_dim`` the readout first passes through one more layer to a latent ``z`` of that width, the last
    layer of the trunk; when ``latent_dim`` equals the readout's width, ``z`` is the readout itself. The MLP head (the action head) then reads only ``z``, and so does a second small MLP, the
    return head, which :meth:`predict_return` evaluates for an auxiliary loss (see
    :class:`uwlab_rl.rsl_rl.return_head_ppo.ReturnHeadPPO`). The return head plays no part in the actions and is
    left out of the exported policy. ``latent_dim=None`` builds the model without ``z`` and without the head.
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
        conv_layers: tuple[tuple[int, int], ...] | list | None = None,
        tcn_width: int = 32,
        latent_dim: int | None = None,
        return_head_hidden_dims: tuple[int, ...] | list[int] | None = None,
    ) -> None:
        self.visual_groups = [g for g in obs_groups[obs_set] if g in visual_groups]
        if not self.visual_groups:
            raise ValueError(f"None of the visual groups {list(visual_groups)} is in {obs_groups[obs_set]}.")
        shapes = [tuple(obs[g].shape[1:]) for g in self.visual_groups]
        if any(len(s) != 3 for s in shapes) or len({s[-1] for s in shapes}) != 1:
            raise ValueError(f"Visual groups must be (batch, cameras, patches, features) of one width: {shapes}")
        self.d_model = d_model
        self.latent_dim = latent_dim
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )
        cameras = sum(s[0] for s in shapes)
        self.pool = AttentionPool(shapes[0][-1], d_model, num_heads, num_queries, ff_dim)
        self.camera_embedding = nn.Parameter(torch.randn(cameras, 1, d_model) * 0.02)
        self.state_token = nn.Linear(self.obs_dim, d_model)
        self.history_token: HistoryEncoder | None = None
        self.history_normalizer: nn.Module = nn.Identity()
        if self.history_groups:
            convs = conv_layers if conv_layers is not None else DEFAULT_CONV_LAYERS.get(self.history)
            if not convs:
                raise ValueError(f"Set conv_layers for a history of {self.history} steps.")
            self.history_token = HistoryEncoder(self.history_dim, self.history, convs, tcn_width, d_model)
            if obs_normalization:
                self.history_normalizer = EmpiricalNormalization(self.history_dim)
        self.readout_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, ff_dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # Optional latent z between the trunk and the heads; the modules are added last and only when asked for,
        # so a model without them keeps its parameter names.
        self.latent: nn.Module | None = None
        self.return_head: nn.Module | None = None
        self.latent_z: torch.Tensor | None = None  # z of the latest forward pass
        if latent_dim is not None:
            # The readout is already d_model wide: at that width z is the readout itself, with no extra layer.
            self.latent = (
                nn.Identity()
                if latent_dim == d_model
                else nn.Sequential(nn.Linear(d_model, latent_dim), resolve_nn_activation(activation))
            )
            hidden = list(return_head_hidden_dims) if return_head_hidden_dims is not None else [latent_dim]
            self.return_head = MLP(latent_dim, 1, hidden, activation)

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        """Non-visual groups: all of them feed the state token, those with a history also feed the memory."""
        flat = [g for g in obs_groups[obs_set] if g not in self.visual_groups]
        self.history_groups = [g for g in flat if obs[g].dim() == 3]
        steps = {int(obs[g].shape[1]) for g in self.history_groups}
        if len(steps) > 1:
            raise ValueError(f"History groups must share one length: {[tuple(obs[g].shape) for g in flat]}")
        self.history = steps.pop() if steps else 1
        self.history_dim = sum(int(obs[g].shape[-1]) for g in self.history_groups)
        return flat, sum(int(obs[g].shape[-1]) for g in flat)

    def _get_latent_dim(self) -> int:
        return self.d_model if self.latent_dim is None else self.latent_dim

    def predict_return(self) -> torch.Tensor:
        """The return head's prediction ``(batch, 1)`` from the ``z`` of the latest forward pass, with gradient."""
        if self.return_head is None or self.latent_z is None:
            raise RuntimeError("predict_return needs latent_dim and a forward pass before it.")
        return self.return_head(self.latent_z)

    def _state(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g][:, -1] if obs[g].dim() == 3 else obs[g] for g in self.obs_groups], dim=-1)

    def _sequence(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.history_groups], dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization:
            self.obs_normalizer.update(self._state(obs))  # type: ignore
            if self.history_groups:
                self.history_normalizer.update(self._sequence(obs).flatten(0, 1))  # type: ignore

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        tokens = [self.state_token(self.obs_normalizer(self._state(obs))).unsqueeze(1)]
        if self.history_token is not None:
            sequence = self._sequence(obs)
            sequence = self.history_normalizer(sequence.flatten(0, 1)).reshape_as(sequence)
            tokens.append(self.history_token(sequence).unsqueeze(1))
        patches = [obs[g] for g in self.visual_groups]
        patches = patches[0] if len(patches) == 1 else torch.cat(patches, dim=1)  # kept in half precision
        batch, cameras = patches.shape[:2]
        pooled = self.pool(patches.flatten(0, 1)).unflatten(0, (batch, cameras)) + self.camera_embedding
        tokens = torch.cat([self.readout_token.expand(batch, -1, -1), *tokens, pooled.flatten(1, 2)], dim=1)
        readout = self.norm(self.transformer(tokens))[:, 0]
        if self.latent is None:
            return readout
        self.latent_z = self.latent(readout)
        return self.latent_z
