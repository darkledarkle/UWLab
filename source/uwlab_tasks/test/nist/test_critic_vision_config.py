# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks that the critic, and only the critic, is told the episode's vision config."""

import torch
import types

from uwlab_tasks.manager_based.manipulation.nist import mdp
from uwlab_tasks.manager_based.manipulation.nist import rectangular_peg_pomdp_rgb_env_cfg as rgb_cfg
from uwlab_tasks.manager_based.manipulation.nist.agents.rsl_rl_ppo_cfg import NISTPomdpRGBPPORunnerCfg
from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS, VisionDegradation


def _env(num_envs: int, only: tuple[str, ...] | None = None):
    """A stand-in environment holding the task's degradation state on CPU."""
    torch.manual_seed(0)
    cfg = {
        "weights": rgb_cfg.DEGRADATION_WEIGHTS if only is None else {name: 1.0 for name in only},
        "blur_noise": rgb_cfg.BLUR_NOISE_LEVELS,
        "occlusion": rgb_cfg.OCCLUSION_TOTALS,
        "occlusion_shapes": rgb_cfg.OCCLUSION_SHAPES,
        "intermittent": rgb_cfg.INTERMITTENT_LEVELS,
    }
    env = types.SimpleNamespace()
    env._vision_degradation = VisionDegradation(cfg, num_envs, 2, "cpu", 0.05, 14.0)
    return env


def test_one_hot_marks_the_config_of_each_environment():
    env = _env(2000)
    one_hot = mdp.vision_config_one_hot(env)
    assert one_hot.shape == (2000, len(CONFIGS)) == (2000, 10)
    assert one_hot.dtype == torch.float32
    assert (one_hot.sum(1) == 1).all()
    assert (one_hot.argmax(1) == env._vision_degradation.config).all()
    assert (one_hot.sum(0) > 0).all()  # every config was drawn


def test_one_hot_follows_a_partial_reset():
    env = _env(2000)
    before = env._vision_degradation.config.clone()
    ids = torch.arange(0, 2000, 2)
    env._vision_degradation.reset(ids)
    after = env._vision_degradation.config
    assert (after[ids] != before[ids]).any()
    assert (after[1::2] == before[1::2]).all()
    assert (mdp.vision_config_one_hot(env).argmax(1) == after).all()


def test_one_hot_stays_ten_wide_when_the_configs_are_restricted():
    only = ("clean", "occlusion_hard")
    one_hot = mdp.vision_config_one_hot(_env(500, only))
    assert one_hot.shape == (500, 10)
    columns = [CONFIGS.index(name) for name in only]
    assert (one_hot[:, columns].sum(0) > 0).all()
    assert one_hot.sum() == one_hot[:, columns].sum() == 500


def test_only_the_critic_reads_the_vision_config():
    observations = rgb_cfg.PomdpRGBObservationsCfg()
    group = observations.vision_config
    assert group.config.func is mdp.vision_config_one_hot
    assert group.enable_corruption is False and group.concatenate_terms is True
    # The group is the only place the term appears, so no other group can pass it to the actor.
    for name, other in observations.__dict__.items():
        if name == "vision_config" or not hasattr(other, "__dict__"):
            continue
        assert all(getattr(term, "func", None) is not mdp.vision_config_one_hot for term in other.__dict__.values())
    # The degradation state is created by the dino term, so the group must come after it.
    names = list(observations.__dict__)
    assert names.index("vision_config") > names.index("dino")
    agent = NISTPomdpRGBPPORunnerCfg()
    assert agent.obs_groups["critic"] == ["proprio", "pointcloud", "vision_config"]
    assert agent.obs_groups["actor"] == ["actor_history", "frame_pose", "dino"]
    assert "vision_config" not in agent.obs_groups["actor"]
