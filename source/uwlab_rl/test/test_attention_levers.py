# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the opt-in PPO attention levers: what they install, when they fall back, and that packed is exact.

All but the last test run on the CPU; the last compares the Triton kernel with the stock layer and needs CUDA.
"""

from __future__ import annotations

import copy
import importlib
import torch

import pytest
import test_return_head as base  # sets up the ``uwlab_rl.rsl_rl`` import without Isaac Lab

levers = importlib.import_module("uwlab_rl.rsl_rl.attention_levers")
ReturnHeadPPO = base.return_head_ppo.ReturnHeadPPO


def _algorithm():
    alg = base._algorithm(ReturnHeadPPO, base._actor(), base._critic())
    base._collect(alg)
    return alg


def _state(alg) -> dict:
    return copy.deepcopy(alg.save())


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


def _untouched(alg) -> bool:
    return "update" not in vars(alg) and all("forward" not in vars(m) for m in alg._raw_actor.modules())


def _stock_update():
    alg = _algorithm()
    return base._update(alg), _state(alg)


def test_levers_off_leave_the_algorithm_untouched_and_say_so(capsys):
    alg = _algorithm()
    with levers.ppo_attention_levers(alg) as state:
        assert _untouched(alg) and not state.active
        result = base._update(alg)
    out = capsys.readouterr().out
    assert "PPO_PACKED_PROJECTIONS=false reason=not requested" in out
    assert "PPO_TINY_ATTENTION=false reason=not requested" in out
    assert "PPO_ATTENTION_CALLS" not in out
    expected, expected_state = _stock_update()
    assert result == expected and _same(_state(alg), expected_state)


def test_packed_projections_update_is_bit_identical_to_stock(capsys):
    alg = _algorithm()
    with levers.ppo_attention_levers(alg, packed_projections=True) as state:
        assert "update" in vars(alg) and all("forward" not in vars(m) for m in alg._raw_actor.modules())
        result = base._update(alg)
        assert all("forward" not in vars(m) for m in alg._raw_actor.modules())  # replaced only during the update
    assert _untouched(alg)
    out = capsys.readouterr().out
    assert "PPO_PACKED_PROJECTIONS=true layers=4" in out  # the pool and three encoder layers
    assert f"PPO_ATTENTION_CALLS update=1 packed={state.calls['packed']} tiny=0 stock=0" in out
    assert state.calls["packed"] == 4 * alg.num_learning_epochs * alg.num_mini_batches
    expected, expected_state = _stock_update()
    assert result == expected and _same(_state(alg), expected_state)


def test_packed_projections_match_stock_outputs_and_gradients_exactly():
    torch.manual_seed(0)
    layer = torch.nn.MultiheadAttention(32, 4, batch_first=True).train()
    calls = {"packed": 0, "tiny": 0, "stock": 0}
    for target, source in ((5, 5), (3, 9)):
        key = torch.randn(6, source, 32)
        query = key if target == source else torch.randn(6, target, 32)
        results = []
        for forward in (layer.forward, lambda *a, **k: levers.packed_attention(calls, layer, layer.forward, *a, **k)):
            layer.zero_grad()
            output = forward(query, key, key, need_weights=False)[0]
            output.square().sum().backward()
            results.append((output.detach(), layer.in_proj_weight.grad.clone(), layer.in_proj_bias.grad.clone()))
        assert all(torch.equal(a, b) for a, b in zip(*results))
    assert calls == {"packed": 2, "tiny": 0, "stock": 0}
    # Calls the lever is not written for run the stock layer: masks, attention weights, evaluation, no gradient.
    x = torch.randn(2, 5, 32)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    levers.packed_attention(calls, layer, layer.forward, x, x, x, key_padding_mask=mask, need_weights=False)
    levers.packed_attention(calls, layer, layer.forward, x, x, x)
    with torch.no_grad():
        levers.packed_attention(calls, layer, layer.forward, x, x, x, need_weights=False)
    layer.eval()
    levers.packed_attention(calls, layer, layer.forward, x, x, x, need_weights=False)
    assert calls == {"packed": 2, "tiny": 0, "stock": 4}


def test_tiny_attention_falls_back_without_cuda_and_packed_stays_on(capsys):
    alg = _algorithm()
    with levers.ppo_attention_levers(alg, packed_projections=True, tiny_attention=True) as state:
        assert len(state.packed_layers) == 4 and not state.tiny_layers
        result = base._update(alg)
    out = capsys.readouterr().out
    assert "PPO_PACKED_PROJECTIONS=true" in out
    assert "PPO_TINY_ATTENTION=false reason=the kernel needs CUDA, the update runs on cpu" in out
    expected, expected_state = _stock_update()
    assert result == expected and _same(_state(alg), expected_state)
    alg = _algorithm()
    with levers.ppo_attention_levers(alg, tiny_attention=True) as state:
        assert _untouched(alg) and not state.active


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda alg: setattr(alg, "actor", torch.nn.Sequential(alg._raw_actor)), "the actor is compiled"),
        (lambda alg: setattr(alg, "use_cuda_graph", True), "replayed from a CUDA graph"),
        (lambda alg: delattr(alg, "_raw_actor"), "no _raw_actor"),
        (lambda alg: [setattr(m, "batch_first", False) for m in levers._attention_layers(alg._raw_actor)], "has no"),
    ],
)
def test_levers_fall_back_when_the_actor_cannot_be_patched(capsys, change, reason):
    alg = _algorithm()
    change(alg)
    with levers.ppo_attention_levers(alg, packed_projections=True, tiny_attention=True) as state:
        assert not state.active and "update" not in vars(alg)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("PPO_PACKED_PROJECTIONS=false reason=") and reason in lines[0]
    assert lines[1].startswith("PPO_TINY_ATTENTION=false reason=") and reason in lines[1]


def test_tiny_attention_start_up_checks(capsys, monkeypatch):
    alg = _algorithm()
    alg.device = "cuda:0"  # only read by the levers here; nothing runs on it
    monkeypatch.setattr(levers, "_kernel_check", lambda layer, device: "the kernel did not compile or run (boom)")
    with levers.ppo_attention_levers(alg, tiny_attention=True) as state:
        assert not state.active
    assert "PPO_TINY_ATTENTION=false reason=the kernel did not compile or run (boom)" in capsys.readouterr().out
    alg.use_mixed_precision = True
    with levers.ppo_attention_levers(alg, tiny_attention=True) as state:
        assert not state.active
    assert "PPO_TINY_ATTENTION=false reason=the update runs under mixed precision" in capsys.readouterr().out
    alg.use_mixed_precision = False
    for layer in levers._attention_layers(alg._raw_actor):
        monkeypatch.setattr(layer, "num_heads", 8)
    with levers.ppo_attention_levers(alg, tiny_attention=True) as state:
        assert not state.active
    assert "PPO_TINY_ATTENTION=false reason=no attention layer is 64 wide with 4 heads" in capsys.readouterr().out


def test_tiny_attention_reports_when_no_call_matches_and_the_update_stays_stock(capsys, monkeypatch):
    alg = _algorithm()
    alg.device = "cuda:0"
    monkeypatch.setattr(levers, "_kernel_check", lambda layer, device: None)
    with levers.ppo_attention_levers(alg, tiny_attention=True) as state:
        assert len(state.tiny_layers) == 4
        alg.device = "cpu"
        result = base._update(alg)  # CPU tensors: every call falls through to the stock layer
    out = capsys.readouterr().out
    assert "PPO_TINY_ATTENTION=true layers=4 of 4" in out
    assert f"PPO_ATTENTION_CALLS update=1 packed=0 tiny=0 stock={4 * 2 * 2}" in out
    assert "PPO_TINY_ATTENTION=false reason=no attention call in the first update had a kernel shape" in out
    expected, expected_state = _stock_update()
    assert result == expected and _same(_state(alg), expected_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernel needs CUDA")
def test_tiny_kernel_matches_the_stock_layer_and_survives_a_kernel_failure(capsys, monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    layer = torch.nn.MultiheadAttention(64, 4, batch_first=True).to(device).train()
    assert levers._kernel_check(layer, device) is None
    state = levers._Levers(None, False, False)
    key = torch.randn(5, 64, 64, device=device)
    query = torch.randn(5, 4, 64, device=device)
    expected = layer(query, key, key, need_weights=False)[0]
    output = levers.tiny_attention(state, True, layer, layer.forward, query, key, key, need_weights=False)[0]
    assert state.calls["tiny"] == 1
    torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-6)
    # Another sequence length is not the kernel's: stock, bit for bit.
    other = levers.tiny_attention(state, True, layer, layer.forward, query[:, :3], key, key, need_weights=False)[0]
    assert state.calls["tiny"] == 1 and torch.equal(other, layer(query[:, :3], key, key, need_weights=False)[0])
    # A kernel that raises turns the lever off and the call still returns the stock result.
    monkeypatch.setattr(levers, "_tiny_block", lambda *args: (_ for _ in ()).throw(RuntimeError("boom")))
    capsys.readouterr()
    failed = levers.tiny_attention(state, True, layer, layer.forward, query, key, key, need_weights=False)[0]
    assert state.tiny_failed and torch.equal(failed, expected)
    assert "PPO_TINY_ATTENTION=false reason=the kernel failed in the update" in capsys.readouterr().out
