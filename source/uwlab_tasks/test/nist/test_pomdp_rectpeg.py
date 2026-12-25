# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the POMDP rectangular-peg task configuration."""

import gymnasium as gym

from uwlab_tasks.manager_based.manipulation.nist import TASK_CONFIGS
from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_env_cfg import NISTRectangularPeg16RelOSCSim2RealEnvCfg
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
    assert set(strategies) == {"start_assembled", "start_grasped", "start_in_air", "start_pickup"}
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
    # start_pickup draws its keypoint from the face the peg rests on (see the pickup test below).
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
        "start_in_air": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
        "start_pickup": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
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
    assert (
        GRASP_KEYPOINTS["wide_faces"][0].pos
        == GRASP_KEYPOINTS["narrow_faces"][0].pos
        == RECTANGULAR_PEG_16MM.grasp_offset.pos
    )


def test_pomdp_task_uses_both_keypoints_for_the_four_gripped_families():
    import math

    from uwlab_tasks.manager_based.manipulation.nist import mdp
    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import RECTANGULAR_PEG_16MM
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import (
        GRASP_KEYPOINTS,
        HAND_SHIFT_RANGE,
        HAND_TOP_SIDE,
        IN_AIR_PEG_RANGE,
        MAX_GRASP_ANGLE,
        MAX_HAND_TILT,
    )

    strategies = _strategies(NISTRectangularPeg16PomdpEnvCfg())
    end = RECTANGULAR_PEG_16MM.grasp_offset
    # One in-air family spans the published in-air heights and the low starts. The hand stays near upright and the
    # peg pivots in it up to the pickup grip's 90 degrees.
    tilts = {"start_in_air": MAX_HAND_TILT}
    assert [round(math.degrees(t), 6) for t in tilts.values()] == [30.0]
    assert IN_AIR_PEG_RANGE == {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (0.015, 0.30)}
    assert strategies["start_in_air"][0].params["pose_range"] == IN_AIR_PEG_RANGE
    assert round(math.degrees(MAX_GRASP_ANGLE), 6) == 90.0
    assert HAND_SHIFT_RANGE == {"x": (-0.005, 0.005), "z": (-0.005, 0.005)}
    for family in ("start_in_air",):
        hand = strategies[family][-1]  # the last step: it sets the fingers itself, to the drawn keypoint's angle
        assert hand.func is mdp.reset_ee_pose_on_grasp_keypoint
        assert hand.params["keypoints"] == tuple(GRASP_KEYPOINTS.values())
        assert hand.params["shares"] == (1 / 2, 1 / 2)
        assert hand.params["pose_range"] == HAND_SHIFT_RANGE
        assert hand.params["max_hand_tilt"] == tilts[family]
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
    # start_pickup pinches the lying peg at the same point, from the top.
    assert strategies["start_pickup"][-1].func is mdp.reset_ee_pose_for_pickup
    assert strategies["start_pickup"][-1].params["keypoints"] == tuple(GRASP_KEYPOINTS.values())
    assert strategies["start_pickup"][-1].params["keypoints"][0][0].pos == end.pos
    # The published task is untouched.
    published = _strategies(NISTRectangularPeg16RelOSCSim2RealEnvCfg())
    assert [step.func for step in published["grasp_asset_in_air"]][1:] == [
        mdp.reset_ee_pose_uniform,
        mdp.grasp_held_asset,
    ]


def test_pomdp_task_starts_close_to_the_hole_without_changing_the_base_task():
    import math

    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import RECTANGULAR_PEG_16MM_BOARD
    from uwlab_tasks.manager_based.manipulation.nist.env_cfg import NIST_BOARD_SIM2REAL_RANGE
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import (
        BOARD_RANGE,
        IN_AIR_PEG_RANGE,
        PICKUP_DROP_RANGE,
    )

    cfg = NISTRectangularPeg16PomdpEnvCfg()
    # The board's centre is drawn in a 10 x 20 cm box, at the published yaw.
    assert cfg.events.reset_board.params["pose_range"] == BOARD_RANGE
    assert BOARD_RANGE["x"] == (0.375, 0.475) and BOARD_RANGE["y"] == (0.0, 0.20)
    assert BOARD_RANGE["yaw"] == (math.pi - math.pi / 12, math.pi + math.pi / 12)
    base = NISTRectangularPeg16RelOSCSim2RealEnvCfg()
    assert base.events.reset_board.params["pose_range"] == NIST_BOARD_SIM2REAL_RANGE
    assert NIST_BOARD_SIM2REAL_RANGE["x"] == (0.3, 0.55) and NIST_BOARD_SIM2REAL_RANGE["y"] == (-0.1, 0.3)
    # The board is placed before the families run, which read the hole's position from it.
    names = list(cfg.events.to_dict())
    assert names.index("reset_board") < names.index("reset_positioning")
    # The in-air peg tip and the pickup drop are drawn within 0.10 m of the hole in x and y; heights are unchanged.
    strategies = _strategies(cfg)
    for family, pose_range in (("start_in_air", IN_AIR_PEG_RANGE), ("start_pickup", PICKUP_DROP_RANGE)):
        place = strategies[family][0].params
        assert place["pose_range"] == pose_range
        assert pose_range["x"] == pose_range["y"] == (-0.10, 0.10)
        assert place["xy_anchor_cfg"].name == "nistboard"
        assert place["xy_anchor_offset"].pos == RECTANGULAR_PEG_16MM_BOARD.assembled_offset.pos
        assert place["support_cfg"].name == "ur5_metal_support"
    assert PICKUP_DROP_RANGE["z"] == (0.095, 0.12)
    assert all(PICKUP_DROP_RANGE[k] == (-math.pi, math.pi) for k in ("roll", "pitch", "yaw"))
    for family in ("start_assembled", "start_grasped"):
        assert all("xy_anchor_cfg" not in step.params for step in strategies[family])


def test_reset_object_pose_uniform_draws_x_and_y_about_the_anchor_and_height_over_the_support(monkeypatch):
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import Offset
    from uwlab_tasks.manager_based.manipulation.nist.mdp import events

    monkeypatch.setattr(events.wp, "to_torch", lambda x: x)
    n = 64
    written = {}
    yaw = torch.full((n,), torch.pi)
    board_quat = torch.stack([torch.zeros(n), torch.zeros(n), torch.sin(yaw / 2), torch.cos(yaw / 2)], dim=1)
    board_pos = torch.tensor([[0.4, 0.1, 0.02]]).repeat(n, 1) + torch.arange(n)[:, None] * torch.tensor([[2.0, 0, 0]])
    scene = {
        "rod": SimpleNamespace(
            write_root_pose_to_sim=lambda pose, env_ids: written.update(pose=pose),
            write_root_velocity_to_sim=lambda vel, env_ids: None,
        ),
        "support": SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0.0, 0.0, -0.013]]).repeat(n, 1))),
        "board": SimpleNamespace(data=SimpleNamespace(root_pos_w=board_pos, root_quat_w=board_quat)),
    }
    env = SimpleNamespace(scene=scene, num_envs=n, device="cpu")
    events.reset_object_pose_uniform(
        env,
        torch.arange(n),
        asset_cfg=SimpleNamespace(name="rod"),
        support_cfg=SimpleNamespace(name="support"),
        pose_range={"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.2, 0.3)},
        xy_anchor_cfg=SimpleNamespace(name="board"),
        xy_anchor_offset=Offset(pos=(0.15, 0.155, 0.003)),
    )
    # Board yawed by pi: the hole is at the board centre minus the offset.
    hole = board_pos[:, :2] - torch.tensor([[0.15, 0.155]])
    offset = written["pose"][:, :2] - hole
    assert offset.abs().max() <= 0.1 + 1e-5 and offset.abs().max() > 0.05
    height = written["pose"][:, 2] + 0.013
    assert height.min() >= 0.2 - 1e-6 and height.max() <= 0.3 + 1e-6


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


def test_pickup_family_pinches_a_lying_peg_from_the_top_on_the_keypoint_for_its_down_face():
    import math
    import torch

    import isaaclab.utils.math as math_utils

    from uwlab_tasks.manager_based.manipulation.nist import mdp
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import (
        GRASP_KEYPOINT_SHARES,
        GRASP_KEYPOINTS,
        PICKUP_FINGERTIP_DEPTH,
        PICKUP_FINGERTIP_MARGIN,
        PICKUP_GRASP_FRACTION,
        PICKUP_KEYPOINT_FOR_DOWN_AXIS,
        PICKUP_MAX_HEIGHT,
        PICKUP_PEG_HALF_SIZE,
    )

    cfg = NISTRectangularPeg16PomdpEnvCfg()
    strategies = _strategies(cfg)
    chain = strategies["start_pickup"]
    assert [step.func for step in chain] == [
        mdp.reset_object_pose_uniform,
        mdp.settle_object_under_gravity,
        mdp.reset_ee_pose_for_pickup,
    ]
    hand = chain[-1]
    assert hand.params["shares"] == tuple(GRASP_KEYPOINT_SHARES["start_pickup"].values()) == (1 / 2, 1 / 2)
    assert hand.params["max_height"] == PICKUP_MAX_HEIGHT == 0.11
    assert hand.params["grasp_fraction"] == PICKUP_GRASP_FRACTION == 0.5  # half start down at the grasp
    # Fingertips hang 9.2 mm below the grasp point, so the lowest hand is 1.7 mm up for a peg on a narrow face (8 mm
    # half-thickness) and 4.7 mm up for a peg on a wide face (5 mm), with the 0.5 mm margin.
    assert hand.params["rest_half_size"] == PICKUP_PEG_HALF_SIZE == (0.008, 0.005)
    lowest = [PICKUP_FINGERTIP_DEPTH + PICKUP_FINGERTIP_MARGIN - half for half in PICKUP_PEG_HALF_SIZE]
    assert [round(h, 4) for h in lowest] == [0.0017, 0.0047]
    assert hand.params["reset_assets"] == ("robot", "rod", "nistboard")
    # The step that places the hand is a keypoint step, so the reset bank keeps its keypoint quotas.
    assert issubclass(mdp.reset_ee_pose_for_pickup, mdp.reset_ee_pose_on_grasp_keypoint)
    acceptance = cfg.events.reset_positioning.params["acceptance_conditions"]
    assert acceptance["pickup_start_accepted"] is mdp.pickup_start_accepted

    # Resting on a narrow face (peg x down) the pads go on the wide faces (keypoint 0), and on a wide face on the narrow
    # ones: in both cases the keypoint's closing axis must be level, across the peg and across its resting face's normal.
    names = list(GRASP_KEYPOINTS)
    assert PICKUP_KEYPOINT_FOR_DOWN_AXIS == (names.index("wide_faces"), names.index("narrow_faces"))
    for down, axis in enumerate(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))):
        offset = list(GRASP_KEYPOINTS.values())[PICKUP_KEYPOINT_FOR_DOWN_AXIS[down]][0]
        closing = math_utils.quat_apply(torch.tensor([offset.quat]), torch.tensor([[0.0, 1.0, 0.0]]))[0]
        assert abs(float(closing @ torch.tensor(axis))) < 1e-6  # perpendicular to the down face's normal
        assert abs(float(closing[2])) < 1e-6  # and to the peg's long axis
    assert math.isclose(math.degrees(hand.params["max_flat_tilt"]), 10.0)


def test_pickup_acceptance_only_judges_pickup_candidates():
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import events

    pickup = SimpleNamespace(accepted=torch.tensor([True, False, False, True]))
    chooser = SimpleNamespace(
        names=["start_assembled", "start_pickup"],
        term_samples=torch.tensor([1, 1, 0, 0]),
        strategies={"start_pickup": [SimpleNamespace(func=pickup)]},
    )
    bank = SimpleNamespace(cfg=SimpleNamespace(params={"reset_term": SimpleNamespace(func=chooser)}))
    env = SimpleNamespace(
        device="cpu", event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=bank))
    )
    ok = events.pickup_start_accepted(env, torch.arange(4))
    assert ok.tolist() == [True, False, True, True]  # a rejected pickup candidate fails; other families pass


def test_grasp_held_asset_takes_one_angle_per_environment(monkeypatch):
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import events

    written = {}
    robot = SimpleNamespace(
        joint_names=["finger_joint", "other"],
        data=SimpleNamespace(joint_pos_limits=torch.tensor([[[0.0, 0.8], [0.0, 0.8]]])),
        write_joint_position_to_sim=lambda position, joint_ids, env_ids: written.update(position=position),
    )
    env = SimpleNamespace(device="cpu", scene={"robot": robot})
    monkeypatch.setattr(events.wp, "to_torch", lambda x: x)
    coupling = {"finger_joint": 1.0, "other": -1.0}
    events.grasp_held_asset(
        env, torch.arange(3), SimpleNamespace(name="robot"), coupling, theta=torch.tensor([0.1, 0.5, 0.9])
    )
    # The driver angle is kept inside the joint limits and the coupled joint follows with its own sign.
    assert torch.allclose(written["position"], torch.tensor([[0.1, -0.1], [0.5, -0.5], [0.8, -0.8]]))


def test_pomdp_task_grips_harder_than_the_base_gripper_without_changing_the_base_task():
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import FINGER_STIFFNESS

    cfg = NISTRectangularPeg16PomdpEnvCfg()
    gripper = cfg.scene.robot.actuators["gripper"]
    assert gripper.stiffness == FINGER_STIFFNESS == 68.0
    assert gripper.damping == 5.0 and gripper.joint_effort_limit == 60.0
    # The reset-time gain randomisation still scales the nominal value.
    assert cfg.events.rand_gripper_gains.params["stiffness_distribution_params"] == (0.5, 2.0)
    assert NISTRectangularPeg16RelOSCSim2RealEnvCfg().scene.robot.actuators["gripper"].stiffness == 17.0


def test_pomdp_task_adds_torsional_friction_to_the_robot_contacts_only_in_this_task():
    def condims(cfg):
        props = cfg.scene.robot.spawn.collision_props
        props = props if isinstance(props, (list, tuple)) else [] if props is None else [props]
        return [p.condim for p in props if hasattr(p, "condim")]

    assert condims(NISTRectangularPeg16PomdpEnvCfg()) == [4]
    assert condims(NISTRectangularPeg16RelOSCSim2RealEnvCfg()) == []


def test_pomdp_task_limits_the_finger_speed_without_changing_the_base_task():
    from isaaclab.envs.mdp.actions import BinaryJointPositionActionCfg

    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_rgb_env_cfg import (
        NISTRectangularPeg16PomdpRGBEnvCfg,
    )

    for cfg in (NISTRectangularPeg16PomdpEnvCfg(), NISTRectangularPeg16PomdpRGBEnvCfg()):
        gripper = cfg.actions.gripper
        assert gripper.speed_limit == 0.77
        assert gripper.speed_limit_scale_range == (0.9, 1.1)
        assert gripper.open_command_expr == {"finger_joint": 0.0}
        assert gripper.close_command_expr == {"finger_joint": 0.785398}
    published = NISTRectangularPeg16RelOSCSim2RealEnvCfg().actions.gripper
    assert type(published) is BinaryJointPositionActionCfg and not hasattr(published, "speed_limit")
