# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GPU check on the real POMDP RGB environment: the critic's vision-config one-hot is that of the running episode.

Run through the GPU claim: ``gpu-claim python -m pytest -q <this file>`` (uses ``UWLAB_TEST_DEVICE`` or ``cuda:0``).
"""

import gymnasium as gym
import os
import torch

import pytest
from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import parse_env_cfg

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS

TASK = "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0"
NUM_ENVS, STEPS = 32, 30
ONLY = ("clean", "intermittent_hard", "blur_noise_easy", "occlusion_medium")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_critic_sees_the_config_of_the_running_episode(tmp_path):
    device = os.environ.get("UWLAB_TEST_DEVICE", "cuda:0")
    cfg = parse_env_cfg(TASK, device=device, num_envs=NUM_ENVS)
    cfg.episode_length_s = 0.5  # 10 steps, so every environment resets several times
    cfg.observations.dino.features.params["degradation"]["weights"] = {name: 1.0 for name in ONLY}
    params = cfg.events.reset_positioning.params
    params["buffer_size"] = 256
    params["precollect_save_path"] = str(tmp_path / "reset_bank.pt")
    cfg.physics_evidence_dir = str(tmp_path / "physics")
    with launch_simulation(cfg, {}):
        env = gym.make(TASK, cfg=cfg)
        try:
            base = env.unwrapped
            degradation = base._vision_degradation
            # Record what each reset draws, independently of what the observation reads later.
            drawn = torch.full((NUM_ENVS,), -1, device=base.device)
            draws = 0
            reset = degradation.reset

            def recording_reset(ids):
                nonlocal draws
                reset(ids)
                drawn[ids] = degradation.config[ids]
                draws += ids.numel()

            degradation.reset = recording_reset
            obs, _ = env.reset()
            allowed = torch.tensor([CONFIGS.index(name) for name in ONLY], device=base.device)
            resets = changed = 0
            seen = set()
            for step in range(STEPS + 1):
                one_hot = obs["vision_config"]
                assert one_hot.shape == (NUM_ENVS, len(CONFIGS)) and one_hot.dtype == torch.float32
                assert (one_hot.sum(1) == 1).all()
                config = one_hot.argmax(1)
                assert (drawn >= 0).all()
                assert (config == drawn).all(), f"step {step}: critic config differs from the episode's draw"
                assert (config == degradation.config).all()
                assert torch.isin(config, allowed).all()
                seen.update(config.tolist())
                if step == STEPS:
                    break
                before = config.clone()
                action = torch.zeros(NUM_ENVS, base.action_manager.total_action_dim, device=base.device)
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated | truncated
                resets += int(done.sum())
                # Right after a reset the observation already carries the new episode's config.
                changed += int((obs["vision_config"].argmax(1)[done] != before[done]).sum())
                assert (obs["vision_config"].argmax(1)[~done] == before[~done]).all()
            assert resets >= 2 * NUM_ENVS and draws >= resets
            assert changed > 0
            assert seen == set(allowed.tolist())
        finally:
            env.close()
