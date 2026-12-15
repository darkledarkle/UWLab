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


def test_pomdp_task_starts_the_closed_families_at_the_touch_angle():
    from uwlab_tasks.manager_based.manipulation.nist import mdp

    strategies = _strategies(NISTRectangularPeg16PomdpEnvCfg())
    assert set(strategies) == {"grasp_asset_in_air", "start_assembled", "start_grasped", "start_random", "start_pickup"}
    for family in ("start_assembled", "start_grasped"):
        close = strategies[family][-1]
        assert close.func is mdp.grasp_held_asset
        assert close.params["theta_range"] == (0.699132, 0.699132)
    # The published task keeps its uniformly random aperture.
    published = _strategies(NISTRectangularPeg16RelOSCSim2RealEnvCfg())
    assert all("theta_range" not in chain[-1].params for chain in published.values())


def test_pomdp_task_has_one_grasp_keypoint_per_kind_of_face():
    import torch

    import isaaclab.utils.math as math_utils

    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import (
        GRASP_KEYPOINT_SHARES,
        GRASP_KEYPOINTS,
        PEG_BOX,
    )

    assert list(GRASP_KEYPOINTS) == ["end", "wide_face", "narrow_face"]
    assert GRASP_KEYPOINT_SHARES == {
        "grasp_asset_in_air": {"end": 1 / 2, "wide_face": 1 / 4, "narrow_face": 1 / 4},
        "start_random": {"end": 1 / 3, "wide_face": 1 / 3, "narrow_face": 1 / 3},
    }
    # Finger angle [rad]: both grasps across the 10 mm thickness share one; across the 16 mm width it is more open.
    assert [theta for _, theta in GRASP_KEYPOINTS.values()] == [0.699132, 0.699132, 0.649846]

    def axis(name, direction):
        """One grasp-frame axis in the peg frame (x along the pad width, y closing, z from fingertips to wrist)."""
        quat = torch.tensor([GRASP_KEYPOINTS[name][0].quat])
        return [round(v) for v in math_utils.quat_apply(quat, torch.tensor([direction]))[0].tolist()]

    # Peg frame: x across the 16 mm width, y across the 10 mm thickness, z along the peg from tip to top.
    assert axis("end", (0.0, 0.0, 1.0)) == [0, 0, 1]  # hand along the peg, coming from the top end
    assert axis("end", (0.0, 1.0, 0.0)) == [0, -1, 0]  # closing across the thickness: pads on the wide faces
    assert axis("wide_face", (0.0, 0.0, 1.0)) == [1, 0, 0]  # hand square to the peg
    assert axis("wide_face", (0.0, 1.0, 0.0)) == [0, 1, 0]  # closing across the thickness: pads on the wide faces
    assert axis("narrow_face", (0.0, 0.0, 1.0)) == [0, 1, 0]  # hand square to the peg
    assert axis("narrow_face", (0.0, 1.0, 0.0)) == [1, 0, 0]  # closing across the width: pads on the narrow faces

    pad_half_width, fingertip_reach = 0.011, 0.0093  # [m] pad edge and fingertip, from the hand's grasp point
    top = PEG_BOX[1][2]
    for name, depth_axis in (("wide_face", 0), ("narrow_face", 1)):
        pos = GRASP_KEYPOINTS[name][0].pos
        assert abs(pos[2] + pad_half_width - top) < 1e-6  # pad edge flush with the peg's top end
        far_face = PEG_BOX[0][depth_axis]
        assert 0.0 <= (pos[depth_axis] - fingertip_reach) - far_face < 0.0005  # fingertips at the far face, not past it


def test_pomdp_task_uses_all_keypoints_only_for_the_in_air_families():
    from uwlab_tasks.manager_based.manipulation.nist import mdp
    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import RECTANGULAR_PEG_16MM
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import (
        GRASP_KEYPOINTS,
        RANDOM_HAND_RANGE,
    )

    strategies = _strategies(NISTRectangularPeg16PomdpEnvCfg())
    end = RECTANGULAR_PEG_16MM.grasp_offset
    shares = {"grasp_asset_in_air": (1 / 2, 1 / 4, 1 / 4), "start_random": (1 / 3, 1 / 3, 1 / 3)}
    for family, jitter in (("grasp_asset_in_air", None), ("start_random", RANDOM_HAND_RANGE)):
        hand = strategies[family][-1]  # the last step: it sets the fingers itself, to the drawn keypoint's angle
        assert hand.func is mdp.reset_ee_pose_on_grasp_keypoint
        assert hand.params["keypoints"] == tuple(GRASP_KEYPOINTS.values())
        assert hand.params["shares"] == shares[family]
        assert hand.params.get("pose_range") == jitter
    # The other families hold the peg by its end only.
    assert [step.func for step in strategies["start_assembled"]][1:] == [
        mdp.reset_ee_pose_on_held_grasp,
        mdp.grasp_held_asset,
    ]
    assert strategies["start_assembled"][1].params["held_asset_graspable_offset"].pose == end.pose
    assert strategies["start_grasped"][1].func is mdp.reset_held_asset_in_gripper
    assert strategies["start_grasped"][1].params["held_asset_graspable_offset"].pose == end.pose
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
