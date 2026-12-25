# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks that the POMDP RGB task trains its actor with the latent z and the return head."""

from rsl_rl.utils import resolve_callable

from uwlab_tasks.manager_based.manipulation.nist.agents.rsl_rl_ppo_cfg import (
    NISTPomdpPPORunnerCfg,
    NISTPomdpRGBPPORunnerCfg,
    RslRlMAPModelCfg,
)


def test_rgb_task_enables_the_latent_and_the_return_head():
    agent = NISTPomdpRGBPPORunnerCfg()
    assert agent.actor.latent_dim == agent.actor.d_model == 64  # z is the readout
    assert agent.actor.return_head_hidden_dims is None  # one hidden layer of latent_dim: 64 -> 64 -> 1
    assert agent.algorithm.return_head_coef == agent.algorithm.value_loss_coef == 1.0
    algorithm = resolve_callable(agent.algorithm.class_name)
    assert algorithm.__name__ == "ReturnHeadPPO"
    # Every other PPO setting is the state task's.
    ours, base = agent.algorithm.to_dict(), NISTPomdpPPORunnerCfg().algorithm.to_dict()
    assert {k: v for k, v in ours.items() if k not in ("class_name", "return_head_coef")} == {
        k: v for k, v in base.items() if k != "class_name"
    }
    assert resolve_callable(agent.actor.class_name).__name__ == "MAPModel"


def test_latent_is_off_by_default_and_for_the_state_task():
    assert RslRlMAPModelCfg().latent_dim is None
    assert NISTPomdpPPORunnerCfg().algorithm.class_name == "PPO"
