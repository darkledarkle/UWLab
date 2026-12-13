# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the POMDP rectangular-peg task configuration."""

import gymnasium as gym

from uwlab_tasks.manager_based.manipulation.nist import TASK_CONFIGS
from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_env_cfg import (
    NISTRectangularPeg16RelOSCSim2RealEnvCfg,
)
from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import NISTRectangularPeg16PomdpEnvCfg

TASK_ID = "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-v0"


def test_pomdp_task_is_registered_outside_the_published_six():
    spec = gym.spec(TASK_ID)
    assert spec.kwargs["env_cfg_entry_point"].endswith(":NISTRectangularPeg16PomdpEnvCfg")
    assert spec.entry_point.endswith(":AssemblyNewtonEnv")
    assert len(TASK_CONFIGS) == 6
    assert issubclass(NISTRectangularPeg16PomdpEnvCfg, NISTRectangularPeg16RelOSCSim2RealEnvCfg)


def test_pomdp_task_runs_at_full_gravity_without_a_curriculum():
    cfg = NISTRectangularPeg16PomdpEnvCfg()
    assert cfg.curriculum.gravity is None
    low, high = cfg.events.variable_gravity.params["gravity_distribution_params"]
    assert low == high == (0.0, 0.0, -9.81)
    assert cfg.events.variable_gravity.params["operation"] == "abs"
    # The published task keeps its curriculum and zero-gravity start.
    published = NISTRectangularPeg16RelOSCSim2RealEnvCfg()
    assert published.curriculum.gravity is not None
    assert published.events.variable_gravity.params["gravity_distribution_params"][0] == (0.0, 0.0, 0.0)


def test_pomdp_task_targets_two_thirds_success_in_sgs():
    cfg = NISTRectangularPeg16PomdpEnvCfg()
    assert cfg.events.reset_positioning.params["sgs"] is True
    assert cfg.events.reset_positioning.params["sgs_target"] == 0.66
    # The published task leaves the sampler at its 0.5 default.
    assert "sgs_target" not in NISTRectangularPeg16RelOSCSim2RealEnvCfg().events.reset_positioning.params


def test_pomdp_task_starts_every_family_just_clear_of_the_peg():
    def closes(cfg):
        strategies = cfg.events.reset_positioning.params["reset_term"].params["strategies"]
        assert set(strategies) == {"grasp_asset_in_air", "start_assembled", "start_grasped"}
        return [chain[-1].params for chain in strategies.values()]

    touch = 0.699132
    for params in closes(NISTRectangularPeg16PomdpEnvCfg()):
        low, high = params["theta_range"]
        assert low == high
        assert 0.0 < touch - low < 0.02  # slightly more open than touching
    # The published task keeps its uniformly random aperture.
    assert all("theta_range" not in params for params in closes(NISTRectangularPeg16RelOSCSim2RealEnvCfg()))


def test_pomdp_task_squares_the_hand_to_the_peg_where_the_peg_is_placed_first():
    from uwlab_tasks.manager_based.manipulation.nist import mdp

    def steps(cfg, family):
        chain = cfg.events.reset_positioning.params["reset_term"].params["strategies"][family]
        return [step.func for step in chain]

    cfg = NISTRectangularPeg16PomdpEnvCfg()
    for family in ("grasp_asset_in_air", "start_assembled"):
        assert mdp.reset_ee_pose_on_held_grasp in steps(cfg, family)
        assert mdp.reset_ee_pose_uniform not in steps(cfg, family)
    # start_grasped already puts the peg into the hand; the published task is untouched.
    assert mdp.reset_ee_pose_on_held_grasp not in steps(cfg, "start_grasped")
    published = NISTRectangularPeg16RelOSCSim2RealEnvCfg()
    assert mdp.reset_ee_pose_on_held_grasp not in steps(published, "grasp_asset_in_air")
