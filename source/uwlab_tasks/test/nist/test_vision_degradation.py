# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the per-episode vision degradation configs of the POMDP RGB task."""

import torch

import pytest

from uwlab_tasks.manager_based.manipulation.nist import rectangular_peg_pomdp_rgb_env_cfg as rgb_cfg
from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS, VisionDegradation

LEVELS = ("easy", "medium", "hard")
STEP_DT, EPISODE_S = 0.05, 20.0


def _degradation(num_envs: int, only: tuple[str, ...] | None = None) -> VisionDegradation:
    """The task's degradation on CPU, with equal weight on every config or on the configs in ``only``."""
    torch.manual_seed(0)
    cfg = {
        "weights": rgb_cfg.DEGRADATION_WEIGHTS if only is None else {name: 1.0 for name in only},
        "blur_noise": rgb_cfg.BLUR_NOISE_LEVELS,
        "occlusion": rgb_cfg.OCCLUSION_TOTALS,
        "intermittent": rgb_cfg.INTERMITTENT_LEVELS,
    }
    return VisionDegradation(cfg, num_envs, 2, "cpu", STEP_DT, EPISODE_S)


def _runs(degradation: VisionDegradation, name: str) -> torch.Tensor:
    return degradation.config == CONFIGS.index(name)


def test_ten_configs_are_clean_plus_three_levels_of_each_type():
    expected = ["clean"] + [
        f"{kind}_{level}" for kind in ("intermittent", "blur_noise", "occlusion") for level in LEVELS
    ]
    assert list(CONFIGS) == expected
    assert rgb_cfg.DEGRADATION_WEIGHTS == {name: 1.0 for name in expected}
    for levels in (rgb_cfg.BLUR_NOISE_LEVELS, rgb_cfg.OCCLUSION_TOTALS, rgb_cfg.INTERMITTENT_LEVELS):
        assert tuple(levels) == LEVELS


def test_equal_weights_draw_every_config_about_equally_often():
    degradation = _degradation(10000)
    share = torch.bincount(degradation.config, minlength=len(CONFIGS)) / degradation.n
    assert (share > 0).all()
    assert (share - 1 / len(CONFIGS)).abs().max() < 0.02


@pytest.mark.parametrize("level", LEVELS)
def test_each_camera_draws_its_own_blur_and_noise_inside_the_level(level):
    degradation = _degradation(4000)
    assert degradation.sigma_px.shape == degradation.noise_std.shape == (4000, 2)
    rows = _runs(degradation, f"blur_noise_{level}")
    assert rows.any()
    for name, drawn in (("sigma_px", degradation.sigma_px), ("noise_std", degradation.noise_std)):
        low, high = rgb_cfg.BLUR_NOISE_LEVELS[level][name]
        assert (drawn[rows] >= low).all() and (drawn[rows] <= high).all()
        # Independent draws: the two cameras rarely land close together, and each spans most of the range.
        apart = (drawn[rows, 0] - drawn[rows, 1]).abs() > 0.05 * (high - low)
        assert apart.float().mean() > 0.8
        assert (drawn[rows].amax(0) - drawn[rows].amin(0) > 0.8 * (high - low)).all()
    other = ~(degradation.config.unsqueeze(1) == torch.tensor([CONFIGS.index(f"blur_noise_{x}") for x in LEVELS])).any(
        1
    )
    assert (degradation.sigma_px[other] == 0).all() and (degradation.noise_std[other] == 0).all()


def test_blur_and_noise_are_redrawn_per_camera_on_reset():
    degradation = _degradation(512, only=("blur_noise_medium",))
    before = degradation.sigma_px.clone()
    ids = torch.arange(0, 512, 2)
    degradation.reset(ids)
    assert (degradation.sigma_px[ids] != before[ids]).all()
    assert torch.equal(degradation.sigma_px[1::2], before[1::2])


@pytest.mark.parametrize("level", LEVELS)
def test_occlusion_shares_sum_to_the_level_total(level):
    degradation = _degradation(4000)
    rows = _runs(degradation, f"occlusion_{level}")
    assert rows.any()
    total = torch.full((int(rows.sum()),), rgb_cfg.OCCLUSION_TOTALS[level])
    torch.testing.assert_close(degradation.occlusion_share[rows].sum(1), total)
    assert (degradation.occlusion_share[rows, 0] != degradation.occlusion_share[rows, 1]).any()
    occluded = (degradation.config.unsqueeze(1) == torch.tensor([CONFIGS.index(f"occlusion_{x}") for x in LEVELS])).any(
        1
    )
    assert (degradation.occlusion_share[~occluded] == 0).all()


@pytest.mark.parametrize("level", LEVELS)
def test_intermittent_ranges_match_the_level(level):
    degradation = _degradation(4000)
    rows = _runs(degradation, f"intermittent_{level}")
    assert rows.any()
    level_cfg = rgb_cfg.INTERMITTENT_LEVELS[level]
    for name, stored in (("frozen_s", degradation.frozen_range), ("live_s", degradation.live_range)):
        expected = torch.tensor(level_cfg[name]) / STEP_DT
        torch.testing.assert_close(stored[rows], expected.expand(int(rows.sum()), 2))
    intermittent = (
        degradation.config.unsqueeze(1) == torch.tensor([CONFIGS.index(f"intermittent_{x}") for x in LEVELS])
    ).any(1)
    assert (degradation.frozen_range[~intermittent] == 0).all()
    assert (degradation.never_step[~intermittent] > degradation.episode_steps).all()


def test_medium_intermittent_loses_a_camera_for_good_in_a_few_episodes():
    degradation = _degradation(8000, only=("intermittent_medium",))
    lost = degradation.never_step <= degradation.episode_steps
    assert (lost.sum(1) <= 1).all()  # never both cameras
    share = lost.any(1).float().mean().item()
    assert 0.03 < share < 0.07  # never_return_prob 0.05
    assert lost[:, 0].any() and lost[:, 1].any()
    easy = _degradation(2000, only=("intermittent_easy",))
    assert (easy.never_step > easy.episode_steps).all()


def _detail(image: torch.Tensor) -> torch.Tensor:
    """High-frequency energy per image: mean squared difference of neighbouring pixels."""
    return (image[..., 1:] - image[..., :-1]).square().mean(dim=(1, 2, 3))


def test_degrade_blurs_each_camera_with_its_own_width():
    degradation = _degradation(32, only=("blur_noise_medium",))
    degradation.noise_std.zero_()  # blur only, so detail left depends on the blur width alone
    image = torch.rand(32, 3, 64, 64)
    side, wrist = degradation.degrade(0, image), degradation.degrade(1, image)
    assert not torch.allclose(side, wrist)
    assert (_detail(side) < _detail(image)).all() and (_detail(wrist) < _detail(image)).all()
    # The camera with the wider blur keeps less detail.
    wider_wrist = degradation.sigma_px[:, 1] > degradation.sigma_px[:, 0]
    assert wider_wrist.any() and (~wider_wrist).any()
    assert torch.equal(_detail(wrist) < _detail(side), wider_wrist)


def test_degrade_uses_the_noise_level_of_the_camera():
    degradation = _degradation(32, only=("blur_noise_hard",))
    degradation.sigma_px.fill_(1e-3)  # a one-tap kernel, so only the noise differs
    degradation.noise_std[:, 0], degradation.noise_std[:, 1] = 0.05, 0.30
    image = torch.full((32, 3, 64, 64), 0.5)
    assert (
        degradation.degrade(1, image).std(dim=(1, 2, 3)) > 3 * degradation.degrade(0, image).std(dim=(1, 2, 3))
    ).all()


def test_degrade_leaves_clean_envs_untouched():
    image = torch.rand(64, 3, 64, 64)
    clean = _degradation(64, only=("clean",))
    for camera in range(2):
        assert torch.equal(clean.degrade(camera, image), image)
    mixed = _degradation(64, only=("clean", "blur_noise_easy"))
    rows = _runs(mixed, "clean")
    assert rows.any() and (~rows).any()
    for camera in range(2):
        out = mixed.degrade(camera, image)
        assert torch.equal(out[rows], image[rows])
        assert (out[~rows] != image[~rows]).flatten(1).any(1).all()
    # Rows follow ``ids`` when only some envs are passed in.
    ids = torch.arange(10, 30)
    out = mixed.degrade(0, image[ids], ids)
    assert torch.equal(out[rows[ids]], image[ids][rows[ids]])
