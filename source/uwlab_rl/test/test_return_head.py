# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU tests of the actor's latent ``z`` with its return head (MAPModel) and of the loss term (ReturnHeadPPO)."""

from __future__ import annotations

import copy
import importlib
import math
import sys
import torch
import types
from pathlib import Path
from tensordict import TensorDict

import pytest

_PKG = Path(__file__).resolve().parents[1] / "uwlab_rl" / "rsl_rl"
if "uwlab_rl.rsl_rl" not in sys.modules:  # import the RSL-RL helpers without Isaac Lab
    sys.modules.setdefault("uwlab_rl", types.ModuleType("uwlab_rl"))
    sub = types.ModuleType("uwlab_rl.rsl_rl")
    sub.__path__ = [str(_PKG)]
    sys.modules["uwlab_rl.rsl_rl"] = sub
map_model = importlib.import_module("uwlab_rl.rsl_rl.map_model")
return_head_ppo = importlib.import_module("uwlab_rl.rsl_rl.return_head_ppo")
exporter = importlib.import_module("uwlab_rl.rsl_rl.exporter")

from rsl_rl.algorithms import PPO  # noqa: E402
from rsl_rl.models import MLPModel  # noqa: E402
from rsl_rl.storage import RolloutStorage  # noqa: E402

N, A, STEPS, Z = 24, 7, 8, 128
GROUPS = {"actor": ["actor_history", "frame_pose", "dino"], "critic": ["state"]}
DISTRIBUTION = {
    "class_name": "HeteroscedasticGaussianDistribution",
    "init_std": 1.0,
    "std_type": "log",
    "std_range": (1e-3, 1e6),
}
# Parameters of the model below with latent_dim=None, counted on the commit before z was added.
PARAMETERS_WITHOUT_LATENT = 225838


def _obs(seed: int = 0, n: int = N) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    return TensorDict(
        {
            "actor_history": torch.randn(n, 16, 9, generator=g),
            "frame_pose": torch.randn(n, 12, generator=g),
            "dino": torch.randn(n, 2, 16, 32, generator=g).to(torch.bfloat16),
            "state": torch.randn(n, 11, generator=g),
        },
        batch_size=[n],
    )


def _actor(latent_dim: int | None = Z, seed: int = 0, **kwargs):
    torch.manual_seed(seed)
    return map_model.MAPModel(
        _obs(), GROUPS, "actor", A, hidden_dims=[64], distribution_cfg=DISTRIBUTION, latent_dim=latent_dim, **kwargs
    )


def _critic(seed: int = 1) -> MLPModel:
    torch.manual_seed(seed)
    return MLPModel(_obs(), GROUPS, "critic", 1, hidden_dims=[32])


def _algorithm(cls, actor, critic, **kwargs):
    storage = RolloutStorage("rl", N, STEPS, _obs(), [A], "cpu")
    alg = cls(
        actor,
        critic,
        storage,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=1e-3,
        gamma=0.99,
        lam=0.9,
        entropy_coef=6e-3,
        value_loss_coef=1.0,
        device="cpu",
        **kwargs,
    )
    alg.train_mode()
    return alg


def _collect(alg, seed: int = 3) -> None:
    """Fill the rollout with a fixed batch: the observations and rewards depend only on ``seed``."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    for step in range(STEPS):
        with torch.inference_mode():
            alg.act(_obs(100 + step))
            rewards = torch.randn(N, generator=g) + 2.0
            dones = torch.rand(N, generator=g) < 0.1
            alg.process_env_step(_obs(200 + step), rewards, dones, {})
    with torch.inference_mode():
        alg.compute_returns(_obs(300))


def _update(alg, seed: int = 5):
    torch.manual_seed(seed)
    return alg.update()


def test_latent_and_heads_have_the_configured_shapes():
    actor = _actor()
    obs = _obs()
    actions = actor(obs)
    assert actions.shape == (N, A)
    assert actor.latent_z.shape == (N, Z)
    assert actor.predict_return().shape == (N, 1)
    assert actor.latent[0].in_features == actor.d_model == 64 and actor.latent[0].out_features == Z
    # Both heads read z and nothing else.
    assert actor.mlp[0].in_features == Z
    assert [m.in_features for m in actor.return_head if isinstance(m, torch.nn.Linear)] == [Z, Z]
    assert actor.return_head[-1].out_features == 1
    sampled = actor(obs, stochastic_output=True)
    assert sampled.shape == (N, A) and actor.output_std.shape == (N, A)
    narrow = _actor(latent_dim=16, return_head_hidden_dims=[8, 4])
    narrow(obs)
    assert narrow.latent_z.shape == (N, 16)
    assert [m.out_features for m in narrow.return_head if isinstance(m, torch.nn.Linear)] == [8, 4, 1]


def test_actions_depend_on_the_observation_only_through_z():
    actor = _actor().eval()
    first, second = _obs(1), _obs(2)
    actions = actor(first)
    torch.testing.assert_close(actions, actor.distribution.deterministic_output(actor.mlp(actor.latent_z)))
    assert not torch.allclose(actions, actor(second))
    # With z pinned, a different observation gives the same actions.
    pinned = torch.randn(N, Z, generator=torch.Generator().manual_seed(0))
    handle = actor.latent.register_forward_hook(lambda module, args, output: pinned)
    torch.testing.assert_close(actor(first), actor(second), rtol=0, atol=0)
    handle.remove()


def test_return_head_is_not_part_of_inference_or_export(tmp_path):
    actor = _actor().eval()
    obs = _obs()
    calls = []
    actor.return_head.register_forward_hook(lambda *args: calls.append(1))
    with torch.inference_mode():
        before = actor(obs)
        sampled = actor(obs, stochastic_output=True)
    assert not calls and sampled.shape == before.shape  # acting never runs the head
    with torch.no_grad():
        for parameter in actor.return_head.parameters():
            parameter.add_(1.0)
    with torch.inference_mode():
        torch.testing.assert_close(actor(obs), before, rtol=0, atol=0)
    # The export wrappers copy the normalizer and the action head only.
    for exported in (actor.as_jit(), actor.as_onnx(), exporter._TorchPolicyExporter(actor)):
        names = [name for name, _ in exported.named_parameters()]
        assert names and not any("return_head" in name for name in names)
    exporter.export_policy_as_jit(actor, str(tmp_path))
    scripted = torch.jit.load(str(tmp_path / "policy.pt"))
    assert not any("return_head" in name for name, _ in scripted.named_parameters())


def test_without_latent_dim_the_model_is_the_old_one():
    old = _actor(latent_dim=None)
    assert old.latent is None and old.return_head is None
    names = list(old.state_dict())
    assert not any(name.startswith(("latent", "return_head")) for name in names)
    assert sum(p.numel() for p in old.parameters()) == PARAMETERS_WITHOUT_LATENT
    assert old.mlp[0].in_features == old.d_model  # the action head reads the transformer readout, as before
    assert old(_obs()).shape == (N, A) and old.latent_z is None
    with pytest.raises(RuntimeError):
        old.predict_return()
    new = _actor()
    added = set(new.state_dict()) - set(names)
    assert set(names) <= set(new.state_dict())
    assert {name.split(".")[0] for name in added} == {"latent", "return_head"}
    # 64 -> 128 (z), 128 -> 128 -> 1 (return head), and the action head's first layer widens from 64 to 128 inputs.
    extra = (64 * Z + Z) + (Z * Z + Z) + (Z + 1) + (Z - 64) * 64
    assert sum(p.numel() for p in new.parameters()) == PARAMETERS_WITHOUT_LATENT + extra


def test_return_loss_gradient_reaches_the_trunk_and_not_the_action_head():
    actor = _actor()
    actor(_obs(), stochastic_output=True)
    target = torch.randn(N, 1, generator=torch.Generator().manual_seed(0))
    (actor.predict_return() - target).pow(2).mean().backward()
    norm = lambda module: math.sqrt(sum(float(p.grad.pow(2).sum()) for p in module.parameters()))  # noqa: E731
    for trunk in (actor.latent, actor.transformer, actor.pool, actor.state_token, actor.history_token):
        assert norm(trunk) > 0
    assert norm(actor.return_head) > 0
    assert all(p.grad is None for p in actor.mlp.parameters())


def test_zero_coefficient_updates_exactly_like_ppo_without_the_head():
    actor, critic = _actor(), _critic()
    plain = _algorithm(PPO, copy.deepcopy(actor), copy.deepcopy(critic))
    zero = _algorithm(return_head_ppo.ReturnHeadPPO, copy.deepcopy(actor), copy.deepcopy(critic), return_head_coef=0.0)
    one = _algorithm(return_head_ppo.ReturnHeadPPO, copy.deepcopy(actor), copy.deepcopy(critic))
    assert zero.return_head_coef == 0.0 and one.return_head_coef == one.value_loss_coef == 1.0
    losses = {}
    for name, alg in (("plain", plain), ("zero", zero), ("one", one)):
        _collect(alg)
        losses[name], _ = _update(alg)
    for key in ("value", "surrogate", "entropy"):
        assert losses["zero"][key] == losses["plain"][key]
    for model in ("actor", "critic"):
        for (name, a), b in zip(getattr(plain, model).named_parameters(), getattr(zero, model).parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0, msg=f"{model}.{name}")
    # Unused, the head stays at its initial weights; with the loss on, the head and the trunk both move.
    start = dict(actor.named_parameters())
    moved = lambda alg, name: not torch.equal(dict(alg.actor.named_parameters())[name], start[name])  # noqa: E731
    assert not moved(zero, "return_head.0.weight")
    assert moved(one, "return_head.0.weight")
    trunk = "transformer.layers.0.linear1.weight"
    assert moved(zero, trunk) and moved(one, trunk)
    assert not torch.equal(dict(one.actor.named_parameters())[trunk], dict(zero.actor.named_parameters())[trunk])
    # The critic's update does not see the return head.
    for a, b in zip(plain.critic.parameters(), one.critic.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_gradient_of_the_total_loss_adds_the_weighted_return_term():
    """On one fixed batch: grad(total) - grad(PPO part) on a trunk weight equals coef * grad(return MSE)."""
    grads = {}
    for coef in (0.0, 1.0, 0.25):
        alg = _algorithm(return_head_ppo.ReturnHeadPPO, _actor(), _critic(), return_head_coef=coef)
        alg.num_learning_epochs = alg.num_mini_batches = 1
        alg.max_grad_norm = 1e9  # no clipping
        alg.schedule = "fixed"
        _collect(alg)
        _update(alg)
        grads[coef] = alg.actor.latent[0].weight.grad.clone()
    full, quarter = grads[1.0] - grads[0.0], grads[0.25] - grads[0.0]
    assert full.norm() > 0
    torch.testing.assert_close(quarter, 0.25 * full, rtol=1e-3, atol=1e-6)


def test_update_reports_the_loss_and_explained_variance():
    alg = _algorithm(return_head_ppo.ReturnHeadPPO, _actor(), _critic())
    values = []
    for _ in range(40):
        _collect(alg)
        loss_dict, stats_dict = _update(alg)
        values.append((loss_dict["return_head"], stats_dict["Return_head/explained_variance"]))
        assert all(math.isfinite(v) for v in values[-1])
        assert values[-1][1] <= 1.0
    assert set(loss_dict) == {"value", "surrogate", "entropy", "return_head"}
    assert values[-1][0] < values[0][0]  # the head fits the fixed batch
    assert values[-1][1] > values[0][1]


def test_actor_without_a_head_trains_as_plain_ppo():
    actor, critic = _actor(latent_dim=None), _critic()
    plain = _algorithm(PPO, copy.deepcopy(actor), copy.deepcopy(critic))
    ours = _algorithm(return_head_ppo.ReturnHeadPPO, copy.deepcopy(actor), copy.deepcopy(critic))
    results = []
    for alg in (plain, ours):
        _collect(alg)
        results.append(_update(alg))
    assert results[0] == results[1]
    assert "return_head" not in results[1][0] and "Return_head/explained_variance" not in results[1][1]
    for a, b in zip(plain.actor.parameters(), ours.actor.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_checkpoint_round_trip_keeps_the_return_head(tmp_path):
    alg = _algorithm(return_head_ppo.ReturnHeadPPO, _actor(), _critic())
    _collect(alg)
    _update(alg)
    torch.save(alg.save(), tmp_path / "model.pt")
    saved = torch.load(tmp_path / "model.pt", weights_only=False)
    assert any(name.startswith("return_head.") for name in saved["actor_state_dict"])
    resumed = _algorithm(return_head_ppo.ReturnHeadPPO, _actor(seed=9), _critic(seed=8))
    resumed.load(saved, None, strict=True)
    for (name, a), b in zip(alg.actor.named_parameters(), resumed.actor.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=name)
    # Both continue identically from the checkpoint.
    for run in (alg, resumed):
        _collect(run, seed=11)
    assert _update(alg, seed=12) == _update(resumed, seed=12)
    # An old checkpoint (no z, no head) does not load into the new architecture.
    old = _algorithm(PPO, _actor(latent_dim=None), _critic())
    with pytest.raises(RuntimeError):
        resumed.load(old.save(), None, strict=True)


def test_latent_at_readout_width_adds_no_layer():
    old = _actor(latent_dim=None)
    same = _actor(latent_dim=old.d_model)
    assert isinstance(same.latent, torch.nn.Identity)
    names = {name for name in same.state_dict() if not name.startswith("return_head.")}
    assert names == set(old.state_dict())
