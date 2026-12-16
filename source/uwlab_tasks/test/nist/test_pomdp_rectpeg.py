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


def _strategies(cfg):
    return cfg.events.reset_positioning.params["reset_term"].params["strategies"]


def test_pomdp_task_starts_the_closed_families_at_the_touch_angle_of_their_keypoint():
    from uwlab_tasks.manager_based.manipulation.nist import mdp
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import GRASP_KEYPOINTS

    strategies = _strategies(NISTRectangularPeg16PomdpEnvCfg())
    assert set(strategies) == {"grasp_asset_in_air", "start_assembled", "start_grasped", "start_random", "start_pickup"}
    # The drawn keypoint's step sets the fingers to that keypoint's touch angle: wide faces 0.699132, narrow 0.647103.
    assert [theta for _, theta in GRASP_KEYPOINTS.values()] == [0.699132, 0.647103]
    for family, func in (
        ("start_assembled", mdp.reset_ee_pose_on_grasp_keypoint),
        ("start_grasped", mdp.reset_held_asset_in_gripper_on_keypoint),
    ):
        step = strategies[family][-1]
        assert step.func is func
        assert step.params["keypoints"] == tuple(GRASP_KEYPOINTS.values())
        assert step.params["gripper_coupling"]
        assert not any(s.func is mdp.grasp_held_asset for s in strategies[family])  # the keypoint step closes the hand
    # start_pickup keeps the end grasp and has no keypoint step.
    assert strategies["start_pickup"][-1].func is mdp.reset_ee_pose_for_pickup
    # The published task keeps its uniformly random aperture.
    published = _strategies(NISTRectangularPeg16RelOSCSim2RealEnvCfg())
    assert all("theta_range" not in chain[-1].params for chain in published.values())


def test_pomdp_task_has_one_grasp_keypoint_per_pair_of_faces():
    import torch

    import isaaclab.utils.math as math_utils

    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import RECTANGULAR_PEG_16MM
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import (
        GRASP_KEYPOINT_SHARES,
        GRASP_KEYPOINTS,
    )

    assert list(GRASP_KEYPOINTS) == ["wide_faces", "narrow_faces"]
    assert GRASP_KEYPOINT_SHARES == {
        "start_assembled": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
        "start_grasped": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
        "grasp_asset_in_air": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
        "start_random": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
    }
    # Finger angle [rad]: across the 10 mm thickness it is the end grasp's; across the 16 mm width it is more open.
    assert [theta for _, theta in GRASP_KEYPOINTS.values()] == [0.699132, 0.647103]

    def axis(name, direction):
        """One grasp-frame axis in the peg frame (x along the pad width, y closing, z from fingertips to wrist)."""
        quat = torch.tensor([GRASP_KEYPOINTS[name][0].quat])
        return [round(v) for v in math_utils.quat_apply(quat, torch.tensor([direction]))[0].tolist()]

    # Peg frame: x across the 16 mm width, y across the 10 mm thickness, z along the peg from tip to top.
    assert axis("wide_faces", (0.0, 0.0, 1.0)) == [0, 0, 1]  # hand along the peg, coming from the top end
    assert axis("wide_faces", (0.0, 1.0, 0.0)) == [0, -1, 0]  # closing across the thickness: pads on the wide faces
    assert axis("narrow_faces", (0.0, 0.0, 1.0)) == [0, 0, 1]  # the same hand direction
    assert axis("narrow_faces", (0.0, 1.0, 0.0)) == [-1, 0, 0]  # closing across the width: pads on the narrow faces
    # Both hold the peg at the end grasp's point, only turned 90 degrees about the peg's long axis.
    assert GRASP_KEYPOINTS["wide_faces"][0].pos == GRASP_KEYPOINTS["narrow_faces"][0].pos == RECTANGULAR_PEG_16MM.grasp_offset.pos


def test_pomdp_task_uses_both_keypoints_for_the_four_gripped_families():
    import math

    from uwlab_tasks.manager_based.manipulation.nist import mdp
    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import RECTANGULAR_PEG_16MM
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import (
        GRASP_KEYPOINTS,
        HAND_SHIFT_RANGE,
        HAND_TOP_SIDE,
        IN_AIR_MAX_PEG_TILT,
        MAX_GRASP_ANGLE,
        RANDOM_MAX_PEG_TILT,
    )

    strategies = _strategies(NISTRectangularPeg16PomdpEnvCfg())
    end = RECTANGULAR_PEG_16MM.grasp_offset
    tilts = {"grasp_asset_in_air": IN_AIR_MAX_PEG_TILT, "start_random": RANDOM_MAX_PEG_TILT}
    assert [round(math.degrees(t), 6) for t in tilts.values()] == [30.0, 60.0]
    assert round(math.degrees(MAX_GRASP_ANGLE), 6) == 45.0
    assert HAND_SHIFT_RANGE == {"x": (-0.005, 0.005), "z": (-0.005, 0.005)}
    for family in ("grasp_asset_in_air", "start_random"):
        hand = strategies[family][-1]  # the last step: it sets the fingers itself, to the drawn keypoint's angle
        assert hand.func is mdp.reset_ee_pose_on_grasp_keypoint
        assert hand.params["keypoints"] == tuple(GRASP_KEYPOINTS.values())
        assert hand.params["shares"] == (1 / 2, 1 / 2)
        assert hand.params["pose_range"] == HAND_SHIFT_RANGE
        assert hand.params["max_asset_tilt"] == tilts[family]
        assert hand.params["max_grasp_angle"] == MAX_GRASP_ANGLE
        assert hand.params["top_side"] == HAND_TOP_SIDE == -1.0  # the wrist camera sits on the hand's -x side
    # The two closed families also draw one keypoint each, at the same shares; the hand hovers at the peg's end.
    for family, func in (
        ("start_assembled", mdp.reset_ee_pose_on_grasp_keypoint),
        ("start_grasped", mdp.reset_held_asset_in_gripper_on_keypoint),
    ):
        step = strategies[family][-1]
        assert step.func is func
        assert step.params["keypoints"] == tuple(GRASP_KEYPOINTS.values())
        assert step.params["shares"] == (1 / 2, 1 / 2)
    assert strategies["start_assembled"][-1].params["gripper_grasp_offset"] == hand.params["gripper_grasp_offset"]
    assert [step.func for step in strategies["start_grasped"]][-1] is mdp.reset_held_asset_in_gripper_on_keypoint
    # Only start_pickup holds the peg by its end alone, with no keypoint step.
    assert not any(isinstance(step.params.get("keypoints"), tuple) for step in strategies["start_pickup"])
    assert strategies["start_pickup"][-1].func is mdp.reset_ee_pose_for_pickup
    assert strategies["start_pickup"][-1].params["held_asset_graspable_offset"].pose == end.pose
    # The published task is untouched.
    published = _strategies(NISTRectangularPeg16RelOSCSim2RealEnvCfg())
    assert [step.func for step in published["grasp_asset_in_air"]][1:] == [
        mdp.reset_ee_pose_uniform,
        mdp.grasp_held_asset,
    ]


def test_reset_bank_keeps_each_keypoint_at_its_quota(monkeypatch, tmp_path):
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import events
    from uwlab_tasks.manager_based.manipulation.nist.utils.state_buffer import StateBuffer

    # 12 candidates per batch: 6 of a family with one grasp, 6 of a family whose keypoints 0, 1, 2 come up 4 : 1 : 1.
    chooser = SimpleNamespace(func=lambda env, ids: None, params={})
    chooser.func.names, chooser.func.term_samples = ["one_grasp", "keypoints"], torch.tensor([0] * 6 + [1] * 6)
    hand = SimpleNamespace(keypoint_samples=torch.tensor([2] * 6 + [0, 0, 0, 0, 1, 2]))
    term = object.__new__(events.reset_accumulator)
    term.buffer = StateBuffer(16, 3, torch.device("cpu"))
    term.names = chooser.func.names
    term.balanced = True
    term.reset_assets = []
    term.readback_asset_pair = None
    term.acceptance_conditions = {"all": lambda env, ids: torch.ones(len(ids), dtype=torch.bool)}
    term.precollect_max_stalled_batches = 2
    term.precollect_save_path = ""
    term._keypoint_terms = {1: hand}
    term._quotas = torch.tensor([[8, 0, 0], [4, 2, 2]])
    monkeypatch.setattr(events, "get_reset_state", lambda env, ids, assets, is_relative: torch.zeros(len(ids), 3))
    term._precollect(SimpleNamespace(num_envs=12, device="cpu"), chooser)

    assert term.buffer.is_full
    cells = term.buffer.tags * 3 + term.buffer.keypoints
    assert torch.bincount(cells, minlength=6).tolist() == [8, 0, 0, 4, 2, 2]
    # The keypoint of each state is saved with the bank; a bank from before keypoints loads as keypoint 0.
    path = str(tmp_path / "bank.pt")
    term.buffer.save(path)
    loaded = StateBuffer(16, 3, torch.device("cpu"))
    loaded.load(path)
    assert loaded.keypoints.tolist() == term.buffer.keypoints.tolist()
    blob = torch.load(path)
    del blob["keypoints"]
    torch.save(blob, path)
    loaded.load(path)
    assert loaded.tags.tolist() == term.buffer.tags.tolist()
