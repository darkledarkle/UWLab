# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of a camera that is live every other step, alone and with the intermittent configs."""

import torch

import pytest

from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS, VisionDegradation

N, STEPS = 64, 120
LEVEL = {"frozen_s": (0.2, 0.6), "live_s": (0.2, 0.6), "never_return_prob": 0.5}


def _make(config: str, period=(2, 1)):
    cfg = {"weights": {config: 1.0}, "intermittent": {"easy": LEVEL}}
    if period:
        cfg["camera_period"] = list(period)
    return VisionDegradation(cfg, N, 2, "cpu", 0.05, 8.0)


def _run(degradation, steps=STEPS, reset_at=None, seed=0):
    """Live masks and pose snapshots per step; the pose is the global step number."""
    torch.manual_seed(seed)
    degradation.reset(torch.arange(N))
    live, snapshot = [], []
    for step in range(steps):
        if reset_at and step == reset_at[0]:
            degradation.reset(reset_at[1])
        live.append(degradation.advance(torch.full((N, 1), float(step))).clone())
        snapshot.append(degradation.snapshot[..., 0].clone())
    return torch.stack(live), torch.stack(snapshot)


def test_side_alternates_and_wrist_is_live_every_step():
    live, snapshot = _run(_make("clean"))
    assert live[0].all() and live[:, :, 1].all()
    side = live[1:, :, 0]
    assert (side[1:] != side[:-1]).all()
    assert (side.sum(1) == N // 2).all(), "envs are spread over both steps"
    # The pose of a held frame is the pose of the step that rendered it.
    steps = torch.arange(STEPS).float()[:, None]
    assert torch.equal(snapshot[..., 0], torch.where(live[..., 0], steps, steps - 1))
    assert torch.equal(snapshot[..., 1], steps.expand(-1, N))


def test_reset_gives_a_fresh_side_frame_whatever_the_parity():
    ids = torch.arange(0, N, 3)
    for at in (10, 11):
        live, snapshot = _run(_make("clean"), reset_at=(at, ids))
        assert live[at, ids].all()
        assert (snapshot[at:, ids] >= at).all(), "no frame from before the reset"


def test_intermittent_is_unchanged_and_both_must_allow():
    plain, halved = _make("intermittent_easy", period=None), _make("intermittent_easy")
    assert CONFIGS[int(plain.weights.argmax())] == "intermittent_easy"
    full, _ = _run(plain)
    half, _ = _run(halved)
    assert torch.equal(plain.frozen, halved.frozen) and torch.equal(plain.timer, halved.timer)
    assert not (half & ~full).any(), "half rate never revives a frozen camera"
    assert torch.equal(half[..., 1], full[..., 1])
    ids = torch.arange(N)
    step = torch.arange(STEPS)[:, None]
    due = ((ids + step) % 2 == 0) | (step == 0)
    assert torch.equal(half[..., 0], full[..., 0] & due)
    assert (~full[..., 0]).any() and half[..., 0].any()


def test_no_period_is_stock_and_a_bad_one_is_rejected():
    default, ones = _make("intermittent_easy", period=None), _make("intermittent_easy", period=(1, 1))
    assert torch.equal(_run(default)[0], _run(ones)[0])
    with pytest.raises(ValueError, match="camera_period"):
        _make("clean", period=(2,))
