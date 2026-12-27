# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the POMDP rectangular-peg task configuration."""

import gymnasium as gym

import pytest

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


def test_pomdp_task_banks_five_families_named_by_the_skill_they_start_at():
    from uwlab_tasks.manager_based.manipulation.nist import mdp
    from uwlab_tasks.manager_based.manipulation.nist import rectangular_peg_pomdp_env_cfg as pomdp

    strategies = _strategies(NISTRectangularPeg16PomdpEnvCfg())
    # The order is the family index in the bank, in the sampler and in the SGS/group_success/<family> logs.
    assert list(strategies) == ["start_assembled", "start_grasped", "start_in_air", "start_at_grasp", "start_reach"]
    assert [[step.func for step in chain] for chain in strategies.values()] == [
        [mdp.reset_held_asset_on_fixed_asset, mdp.reset_ee_pose_uniform, mdp.relabel_by_symmetry, mdp.touch_grasp],
        [mdp.reset_ee_pose_uniform, mdp.reset_held_asset_in_gripper, mdp.relabel_by_symmetry, mdp.touch_grasp],
        [mdp.reset_ee_pose_uniform, mdp.reset_held_asset_in_gripper, mdp.relabel_by_symmetry, mdp.touch_grasp],
        [mdp.reset_object_pose_uniform, mdp.settle_object_under_gravity, mdp.top_down_pinch],
        [mdp.reset_object_pose_uniform, mdp.settle_object_under_gravity, mdp.top_down_pinch],
    ]
    # Nothing about the peg's faces is left in the task or in the reset steps.
    for name in ("GRASP_KEYPOINTS", "GRASP_KEYPOINT_SHARES", "PICKUP_KEYPOINT_FOR_DOWN_AXIS", "PEG_BOX", "BOARD_RANGE"):
        assert not hasattr(pomdp, name)
    removed = ("reset_ee_pose_on_grasp_keypoint", "reset_held_asset_in_gripper_on_keypoint", "reset_ee_pose_for_pickup")
    for name in removed:
        assert not hasattr(mdp, name)
    for chain in strategies.values():
        for step in chain:
            peg_params = {"keypoints", "shares", "keypoint_for_down_axis", "rest_half_size", "object_box"}
            assert not peg_params & set(step.params)
    # The published task is untouched: three families, each ending with the uniformly random opening.
    published = _strategies(NISTRectangularPeg16RelOSCSim2RealEnvCfg())
    assert list(published) == ["grasp_asset_in_air", "start_assembled", "start_grasped"]
    assert all(chain[-1].func is mdp.grasp_held_asset for chain in published.values())
    assert all("theta_range" not in chain[-1].params for chain in published.values())


def test_held_families_place_part_and_hand_as_published_and_close_the_fingers_until_they_touch():
    import math

    from uwlab_tasks.manager_based.manipulation.nist import env_cfg, mdp
    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import (
        RECTANGULAR_PEG_16MM,
        RECTANGULAR_PEG_16MM_BOARD,
    )

    strategies = _strategies(NISTRectangularPeg16PomdpEnvCfg())
    published = _strategies(NISTRectangularPeg16RelOSCSim2RealEnvCfg())
    pairs = {"start_assembled": "start_assembled", "start_grasped": "start_grasped"}
    for family, source in pairs.items():
        for step, original in zip(strategies[family][:-2], published[source][:-1], strict=True):
            assert step.func is original.func
            # Part and hand are placed without the symmetry draw: it would put the hand on the peg's other end.
            if "symmetry_id" in original.params:
                assert original.params["symmetry_id"] == "nist_rect" and step.params["symmetry_id"] is None
            changed = ("ik_iterations", "symmetry_id", "grasp_frame_range")
            ours = {k: v for k, v in step.params.items() if k not in changed}
            theirs = {k: v for k, v in original.params.items() if k not in changed}
            assert {k: getattr(v, "name", v) for k, v in ours.items()} == {
                k: getattr(v, "name", v) for k, v in theirs.items()
            }
            # More iterations than published, so the check on the hand's arrival passes.
            if "ik_iterations" in step.params:
                assert step.params["ik_iterations"] == env_cfg.SKILL_IK_ITERATIONS == 30
    # Published ranges: the assembly profile out to 1.5, the hover 70-80 mm over the hole, the in-air box.
    assert strategies["start_assembled"][0].params["assembly_fraction_range"] == (0.0, 1.5)
    assert strategies["start_assembled"][1].params["pose_range"] == env_cfg.GRASP_POSE_RANGE
    hover = strategies["start_grasped"][0].params
    assert hover["pose_range"] == env_cfg.GRASPED_HOVER_POSE_RANGE and hover["pose_range"]["z"] == (0.07, 0.08)
    assert hover["anchor_offset"].pos == RECTANGULAR_PEG_16MM_BOARD.assembled_offset.pos
    in_hand = strategies["start_grasped"][1].params
    assert in_hand["held_asset_graspable_offset"].pose == RECTANGULAR_PEG_16MM.grasp_offset.pose
    centre = {"start_assembled": "hand", "start_grasped": "part", "start_in_air": "part"}
    # The symmetry is drawn after the hand is on the part, as a relabelling that leaves the part where it is.
    for family in centre:
        relabel = strategies[family][-2]
        assert relabel.func is mdp.relabel_by_symmetry
        assert relabel.params["symmetry_id"] == "nist_rect" and relabel.params["asset_cfg"].name == "rod"
    # In the air: the hand anywhere in the published box at the published hand tilt, the part placed into it.
    air_hand, air_part = strategies["start_in_air"][:2]
    box = air_hand.params["pose_range"]
    assert (box["x"], box["y"], box["z"]) == ((0.3, 0.55), (-0.1, 0.3), (0.10, 0.30))
    assert {k: box[k] for k in ("x", "y", "z")} == {k: env_cfg.ROD_AIR_RANGE[k] for k in ("x", "y", "z")}
    assert {k: box[k] for k in ("roll", "pitch", "yaw")} == {
        k: env_cfg.GRASP_POSE_RANGE.get(k, (0.0, 0.0)) for k in ("roll", "pitch", "yaw")
    }
    assert air_hand.params["anchor_cfg"].name == "ur5_metal_support" and air_hand.params["ik_iterations"] == 30
    assert air_part.func is mdp.reset_held_asset_in_gripper and air_part.params["symmetry_id"] is None
    # Where the part is placed into the hand, the hold varies: 5 mm along and across the pads, 5 deg in their plane.
    jitter = {"x": (-0.005, 0.005), "z": (-0.005, 0.005), "pitch": (-math.radians(5.0), math.radians(5.0))}
    assert env_cfg.HELD_GRASP_JITTER == jitter
    assert air_part.params["grasp_frame_range"] == jitter
    assert strategies["start_grasped"][1].params["grasp_frame_range"] == jitter
    assert "held_asset_inhand_range" in air_part.params and not air_part.params["held_asset_inhand_range"]
    assert "grasp_frame_range" not in published["start_grasped"][1].params
    assert air_part.params["held_asset_graspable_offset"].pose == RECTANGULAR_PEG_16MM.grasp_offset.pose
    # The last step closes on the part by measured clearance until the pads touch it.
    for family in centre:
        close = strategies[family][-1].params
        assert close["gap_range"] == env_cfg.TOUCH_GAP_RANGE == (0.00002, 0.00008)  # touching: 0.02-0.08 mm in all
        assert close["centre_by"] == centre[family]  # a part with its own place is not moved: the hand is
        assert close["pad_cfg"].body_names == ["left_inner_finger", "right_inner_finger"]
        assert close["held_asset_cfg"].name == "rod"
        assert "max_tilt" not in close


def test_grasp_frame_range_moves_the_hold_in_the_hands_frame_about_the_grasp_point(monkeypatch):
    import math
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation import assembly_symmetry as sym
    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import RECTANGULAR_PEG_16MM, Offset
    from uwlab_tasks.manager_based.manipulation.nist.mdp import events

    monkeypatch.setattr(events.wp, "to_torch", lambda x: x)
    torch.manual_seed(0)
    n = 256
    hand_quat = torch.nn.functional.normalize(torch.randn(n, 4), dim=1)
    hand_pos = torch.randn(n, 3)
    written = {}
    robot_data = SimpleNamespace(body_link_pos_w=hand_pos[:, None], body_link_quat_w=hand_quat[:, None])
    robot = SimpleNamespace(data=robot_data)
    held = SimpleNamespace(
        write_root_pose_to_sim=lambda pose, env_ids: written.update(pose=pose),
        write_root_velocity_to_sim=lambda velocity, env_ids: None,
    )
    env = SimpleNamespace(device="cpu", num_envs=n, scene={"robot": robot, "rod": held})
    grasp = RECTANGULAR_PEG_16MM.grasp_offset

    def place(grasp_frame_range):
        events.reset_held_asset_in_gripper(
            env,
            torch.arange(n),
            SimpleNamespace(name="robot", body_ids=[0]),
            SimpleNamespace(name="rod"),
            grasp,
            Offset(),
            grasp_frame_range=grasp_frame_range,
        )
        pos, quat = written["pose"][:, :3], written["pose"][:, 3:]
        # The part's grasp frame, seen from the hand.
        point = sym.apply(sym.inv(hand_quat), pos + sym.apply(quat, torch.tensor(grasp.pos).expand(n, 3)) - hand_pos)
        turn = sym.mul(sym.inv(hand_quat), sym.mul(quat, torch.tensor(grasp.quat).expand(n, 4)))
        return point, turn

    point, turn = place(None)
    assert point.abs().max() < 1e-5 and turn[:, :3].abs().max() < 1e-5  # on the hand's grasp frame
    point, turn = place({"x": (-0.005, 0.005), "z": (-0.005, 0.005), "pitch": (-math.radians(5), math.radians(5))})
    # Moved up to 5 mm along x and z of the hand's frame, never along y, the closing direction.
    assert point[:, 1].abs().max() < 1e-5
    assert 0.004 < point[:, 0].abs().max() <= 0.005 + 1e-6 and 0.004 < point[:, 2].abs().max() <= 0.005 + 1e-6
    # Turned up to 5 deg about y only, about the grasp point: the part's faces stay parallel to the pads.
    angle = 2 * torch.atan2(turn[:, :3].norm(dim=1), turn[:, 3].abs())
    assert math.radians(4) < angle.max() <= math.radians(5) + 1e-5
    assert turn[:, [0, 2]].abs().max() < 1e-5


def test_a_part_hanging_over_an_edge_is_told_from_one_lying_on_the_surface():
    import math
    import torch

    from uwlab_tasks.manager_based.manipulation.nist.mdp.events import underside_overhang

    # A 50 x 10 x 10 mm bar lying along x: points on a grid over its bottom and top faces.
    x, y = torch.meshgrid(torch.linspace(-0.025, 0.025, 51), torch.linspace(-0.005, 0.005, 11), indexing="ij")
    bottom = torch.stack([x.flatten(), y.flatten(), torch.zeros(x.numel())], dim=1)
    points = torch.cat([bottom, bottom + torch.tensor([0.0, 0.0, 0.01])])[None]
    low = points[..., 2] < 0.001
    angles = torch.arange(24) * (2 * math.pi / 24)
    directions = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)

    def overhang(contact):
        return float(underside_overhang(points, contact, 0.001, directions))

    assert overhang(low) == 0.0  # the whole bottom face on the surface
    assert overhang(low & (points[..., 0] < 0.0155)) == pytest.approx(0.010, abs=1e-6)  # 10 mm past an edge
    assert overhang(low & (points[..., 0].abs() < 0.0055)) == pytest.approx(0.020, abs=1e-6)  # balanced on a ridge
    assert overhang(torch.zeros_like(low)) == float("inf")  # not in contact at all
    # Leaning on one end: only the points near that end are low, and they are in contact.
    tilted = points.clone()
    tilted[..., 2] += (tilted[..., 0] + 0.025) * 0.5
    assert float(underside_overhang(tilted, tilted[..., 2] < 0.001, 0.001, directions)) == 0.0


def test_start_in_air_form_is_a_choice_of_the_recipe():
    import math

    from uwlab_tasks.manager_based.manipulation.nist import env_cfg, mdp
    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import RECTANGULAR_PEG_16MM

    kwargs = dict(held_graspable_offset=RECTANGULAR_PEG_16MM.grasp_offset, held_symmetry_id="nist_rect")
    # Published pairing (part drawn in the box, hand aimed at it), with a cap on how far the hand may be askew to it.
    published = env_cfg.make_skill_reset_positioning(in_air="published", **kwargs).params["strategies"]["start_in_air"]
    assert [step.func for step in published] == [
        mdp.reset_object_pose_uniform, mdp.reset_ee_pose_uniform, mdp.relabel_by_symmetry, mdp.touch_grasp
    ]
    assert published[0].params["pose_range"] == env_cfg.ROD_AIR_RANGE and published[0].params["symmetry_id"] is None
    assert published[-1].params["centre_by"] == "hand" and "max_tilt" not in published[-1].params
    capped = env_cfg.make_skill_reset_positioning(
        in_air="published", in_air_max_tilt=math.radians(10.0), **kwargs
    ).params["strategies"]
    close = capped["start_in_air"][-1].params
    assert math.isclose(close["max_tilt"], math.radians(10.0))
    assert close["held_asset_grasp_offset"].pose == RECTANGULAR_PEG_16MM.grasp_offset.pose
    assert close["gripper_grasp_offset"].pose == env_cfg.GRIPPER_GRASP_OFFSET.pose
    assert all("max_tilt" not in capped[name][-1].params for name in ("start_assembled", "start_grasped"))
    # The hand drawn in the published box with the published hand tilt, and the part placed into it.
    in_hand = env_cfg.make_skill_reset_positioning(**kwargs).params["strategies"]["start_in_air"]
    assert [step.func for step in in_hand] == [
        mdp.reset_ee_pose_uniform, mdp.reset_held_asset_in_gripper, mdp.relabel_by_symmetry, mdp.touch_grasp
    ]
    box = in_hand[0].params["pose_range"]
    assert {k: box[k] for k in ("x", "y", "z")} == {k: env_cfg.ROD_AIR_RANGE[k] for k in ("x", "y", "z")}
    assert {k: box[k] for k in ("roll", "pitch", "yaw")} == {
        k: env_cfg.GRASP_POSE_RANGE.get(k, (0.0, 0.0)) for k in ("roll", "pitch", "yaw")
    }
    assert in_hand[0].params["anchor_cfg"].name == "ur5_metal_support" and in_hand[0].params["ik_iterations"] == 30
    assert in_hand[1].params["symmetry_id"] is None and in_hand[-1].params["centre_by"] == "part"
    with pytest.raises(ValueError):
        env_cfg.make_skill_reset_positioning(in_air="other", **kwargs)


def test_relabel_by_symmetry_leaves_the_peg_where_it_is_and_draws_every_equivalent_root_pose(monkeypatch):
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation import assembly_symmetry as sym
    from uwlab_tasks.manager_based.manipulation.nist.mdp import events

    monkeypatch.setattr(events.wp, "to_torch", lambda x: x)
    torch.manual_seed(0)
    n = 400
    quat = torch.nn.functional.normalize(torch.randn(n, 4), dim=1)
    state = torch.cat([torch.randn(n, 3), quat, torch.zeros(n, 6)], dim=1)
    written = {}
    asset = SimpleNamespace(
        data=SimpleNamespace(root_state_w=state),
        write_root_pose_to_sim=lambda pose, env_ids: written.update(pose=pose, env_ids=env_ids),
    )
    env = SimpleNamespace(device="cpu", num_envs=n, scene={"rod": asset})
    events.relabel_by_symmetry(env, torch.arange(n), SimpleNamespace(name="rod"), "nist_rect")
    pos, new_quat = written["pose"][:, :3], written["pose"][:, 3:]
    # The eight corners of the 15.7 x 9.8 x 50 mm peg (root at one end) are the same set of points as before.
    corners = torch.tensor([[x, y, z] for x in (-0.00785, 0.00785) for y in (-0.0049, 0.0049) for z in (0.0, 0.05)])
    before = state[:, None, :3] + sym.apply(quat[:, None].expand(n, 8, 4), corners.expand(n, 8, 3))
    after = pos[:, None] + sym.apply(new_quat[:, None].expand(n, 8, 4), corners.expand(n, 8, 3))
    assert torch.cdist(before, after).amin(dim=2).max() < 1e-5
    # Half keep their root end and half swap it; of each, half are turned about the long axis.
    moved = (pos - state[:, :3]).norm(dim=1)
    swapped = moved > 0.04  # the root went to the other end, 50 mm away
    assert ((moved < 1e-6) | swapped).all()
    assert 0.4 < swapped.float().mean() < 0.6
    turned = (sym.mul(sym.inv(quat), new_quat)[:, 3].abs() < 0.5) & ~swapped  # a half turn about z has w = 0
    assert 0.15 < turned.float().mean() < 0.35


def test_touch_grasp_tilt_is_measured_between_the_approach_axes_of_hand_and_part():
    import math
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import RECTANGULAR_PEG_16MM, Offset
    from uwlab_tasks.manager_based.manipulation.nist.mdp import grasp_starts

    def about_x(angle):
        return [math.sin(angle / 2), 0.0, 0.0, math.cos(angle / 2)]

    term = object.__new__(grasp_starts.touch_grasp)
    hand = torch.tensor([about_x(0.0), about_x(0.0), about_x(0.3), about_x(0.0)])
    # The part: upright, tilted 0.2 rad, tilted 0.3 rad with the hand, and upside down (the other root label).
    part = torch.tensor([about_x(0.0), about_x(0.2), about_x(0.3), about_x(math.pi)])
    term._ee_pose = lambda env_ids: (None, hand[env_ids])
    term.held = SimpleNamespace(data=SimpleNamespace(root_state_w=torch.cat([torch.zeros(4, 3), part], dim=1)))
    orig = grasp_starts.wp.to_torch
    grasp_starts.wp.to_torch = lambda x: x
    try:
        tilt = term.grasp_tilt(torch.arange(4), RECTANGULAR_PEG_16MM.grasp_offset, Offset())
    finally:
        grasp_starts.wp.to_torch = orig
    assert torch.allclose(tilt, torch.tensor([0.0, 0.2, 0.0, 0.0]), atol=1e-3)


def test_at_rest_families_drop_the_part_over_the_board_box_and_pinch_it_from_above():
    import math

    from uwlab_tasks.manager_based.manipulation.nist import env_cfg

    cfg = NISTRectangularPeg16PomdpEnvCfg()
    strategies = _strategies(cfg)
    board = cfg.events.reset_board.params["pose_range"]
    for family in ("start_at_grasp", "start_reach"):
        drop, settle, pinch = (step.params for step in strategies[family])
        # Dropped anywhere over the box the board's centre is drawn in, at any orientation, and left to settle.
        assert drop["pose_range"] == env_cfg.AT_REST_DROP_RANGE
        assert drop["pose_range"]["x"] == board["x"] and drop["pose_range"]["y"] == board["y"]
        assert drop["pose_range"]["z"] == (0.095, 0.12)
        assert all(drop["pose_range"][k] == (-math.pi, math.pi) for k in ("roll", "pitch", "yaw"))
        assert drop["support_cfg"].name == "ur5_metal_support" and "xy_anchor_cfg" not in drop
        # Settled until at rest, at most 3 s, and kept only where it lies on the board or the table alone.
        assert settle["settle_time_s"] == 3.0 and settle["reset_assets"] == ("robot", "rod", "nistboard")
        assert settle["surface_names"] == ("nistboard", "table")
        assert pinch["held_asset_cfg"].name == "rod" and pinch["ik_iterations"] == 30
    grasp, reach = strategies["start_at_grasp"][-1].params, strategies["start_reach"][-1].params
    # At the grasp: the pinch pose with a little jitter, fingers open around the part by at least 1.5 mm a side.
    assert grasp["xy_jitter"] == 0.005 and math.isclose(grasp["yaw_jitter"], math.radians(10.0))
    assert grasp["fingers"] == "clear" and grasp["finger_clearance"] == 0.0015 and "raise_range" not in grasp
    # Reaching: up to 110 mm above it, 20 mm aside and 30 degrees turned, fingers at any opening.
    assert reach["raise_range"] == (0.0, 0.11) and reach["xy_jitter"] == 0.02
    assert math.isclose(reach["yaw_jitter"], math.radians(30.0)) and reach["fingers"] == "any"


def test_pomdp_task_uses_the_published_board_box_and_checks_more_before_banking_a_state():
    import math

    from uwlab_tasks.manager_based.manipulation.nist import mdp
    from uwlab_tasks.manager_based.manipulation.nist.env_cfg import NIST_BOARD_SIM2REAL_RANGE

    cfg = NISTRectangularPeg16PomdpEnvCfg()
    base = NISTRectangularPeg16RelOSCSim2RealEnvCfg()
    assert cfg.events.reset_board.params["pose_range"] == NIST_BOARD_SIM2REAL_RANGE
    assert base.events.reset_board.params["pose_range"] == NIST_BOARD_SIM2REAL_RANGE
    assert NIST_BOARD_SIM2REAL_RANGE["x"] == (0.3, 0.55) and NIST_BOARD_SIM2REAL_RANGE["y"] == (-0.1, 0.3)
    assert NIST_BOARD_SIM2REAL_RANGE["yaw"] == (math.pi - math.pi / 12, math.pi + math.pi / 12)
    # The board is placed before the families run, which read the hole's position from it.
    names = list(cfg.events.to_dict())
    assert names.index("reset_board") < names.index("reset_positioning")
    # The three published collision gates, then: the start pose could be built, the hand arrived, the part rests.
    gates = cfg.events.reset_positioning.params["acceptance_conditions"]
    published = list(base.events.reset_positioning.params["acceptance_conditions"])
    assert published == ["robot_self_collision_free", "object_collision_free", "robot_collision_free"]
    assert list(gates) == published + ["start_pose_feasible", "hand_reached_target", "held_object_in_workspace"]
    assert gates["start_pose_feasible"] is mdp.start_pose_feasible
    assert gates["hand_reached_target"] is mdp.hand_reached_target
    assert gates["held_object_in_workspace"] is mdp.held_object_in_workspace
    assert cfg.events.reset_positioning.params["balanced"] is True


def test_pomdp_gripper_target_starts_at_close_for_starts_that_hold_the_part(monkeypatch):
    import torch
    from types import SimpleNamespace

    from uwlab_assets.robots.ur7e_robotiq_gripper import finger_action

    from uwlab_tasks.manager_based.manipulation.nist import mdp

    cfg = NISTRectangularPeg16PomdpEnvCfg()
    assert cfg.actions.gripper.clamped_margin == 0.0
    assert cfg.actions.gripper.clamped_fn is mdp.starts_holding_part
    assert NISTRectangularPeg16PomdpEnvCfg().actions.gripper.speed_limit == 0.77
    monkeypatch.setattr(finger_action.wp, "to_torch", lambda x: x)

    def target_after_reset(margin, clamped_fn, env_ids):
        action = object.__new__(finger_action.RateLimitedBinaryJointPositionAction)
        action.cfg = SimpleNamespace(
            speed_limit=0.77, speed_limit_scale_range=(1.0, 1.0), clamped_margin=margin, clamped_fn=clamped_fn
        )
        action._env = SimpleNamespace(num_envs=4, device="cpu")
        action._asset = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[0.2], [0.55], [0.685], [0.7]])))
        action._joint_ids_t = [0]
        action._close_command = torch.tensor([[0.785398]])
        action._target = torch.full((4, 1), -1.0)
        action._max_step = torch.zeros(4, 1)
        action._speed = 0.0077
        action._raw_actions = torch.zeros(4, 1)
        action.reset(env_ids)
        return action._target.flatten().tolist()

    close = 0.785398
    # Without the function: the opening the reset left, or the close command within the margin of it.
    assert target_after_reset(0.0, None, None) == pytest.approx([0.2, 0.55, 0.685, 0.7])
    assert target_after_reset(0.15, None, None) == pytest.approx([0.2, 0.55, close, close])
    # With it, the environments it names start at the close command at any opening; the others keep theirs.
    seen = []

    def holds(env, env_ids):
        seen.append(env_ids.tolist())
        return torch.tensor([False, True, True, False])[env_ids]

    assert target_after_reset(0.0, holds, None) == pytest.approx([0.2, close, close, 0.7])
    assert target_after_reset(0.0, holds, torch.tensor([1, 3])) == pytest.approx([-1.0, close, -1.0, 0.7])
    assert seen == [[0, 1, 2, 3], [1, 3]]


def test_starts_holding_part_names_the_families_that_end_with_the_pads_on_the_part():
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import grasp_starts

    touch = SimpleNamespace(func=object.__new__(grasp_starts.touch_grasp))
    other = SimpleNamespace(func=lambda *a, **k: None)
    pinch = SimpleNamespace(func=object.__new__(grasp_starts.top_down_pinch))
    chooser = SimpleNamespace(
        names=["held_a", "at_rest", "held_b"],
        strategies={"held_a": [other, touch], "at_rest": [other, pinch], "held_b": [touch]},
    )
    bank = SimpleNamespace(
        cfg=SimpleNamespace(params={"reset_term": SimpleNamespace(func=chooser)}),
        sampled_tags=torch.tensor([0, 1, 2, 1, 0]),  # the family each environment's episode started from
    )
    env = SimpleNamespace(
        device="cpu", event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=bank))
    )
    assert grasp_starts.starts_holding_part(env, torch.arange(5)).tolist() == [True, False, True, False, True]
    assert grasp_starts.starts_holding_part(env, torch.tensor([3, 4])).tolist() == [False, True]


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


def test_reset_bank_fills_each_family_to_its_quota_and_reports_acceptance(monkeypatch, tmp_path, capsys):
    import json
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import events
    from uwlab_tasks.manager_based.manipulation.nist.utils.state_buffer import StateBuffer

    # 12 candidates per batch: 8 of the first family, 4 of the second, whose last two are rejected.
    chooser = SimpleNamespace(func=lambda env, ids: None, params={})
    chooser.func.names, chooser.func.term_samples = ["easy", "hard"], torch.tensor([0] * 8 + [1] * 4)
    term = object.__new__(events.reset_accumulator)
    term.buffer = StateBuffer(16, 3, torch.device("cpu"))
    term.names = chooser.func.names
    term.balanced = True
    term.reset_assets = []
    term.readback_asset_pair = None
    term.acceptance_conditions = {"gate": lambda env, ids: torch.tensor([True] * 10 + [False] * 2)}
    term.precollect_max_stalled_batches = 2
    term.precollect_save_path = ""
    term._quotas = torch.tensor([8, 8])
    monkeypatch.setattr(events, "get_reset_state", lambda env, ids, assets, is_relative: torch.zeros(len(ids), 3))
    term._precollect(SimpleNamespace(num_envs=12, device="cpu"), chooser)

    assert term.buffer.is_full
    assert torch.bincount(term.buffer.tags, minlength=2).tolist() == [8, 8]
    # Four batches were needed for the second family; every candidate and rejection is counted per family.
    report = term.precollect_report
    assert report["accepted_per_family"] == {"easy": 8, "hard": 8}
    assert report["candidates_per_family"] == {"easy": 32, "hard": 16}
    assert report["passed_per_family"] == {"easy": 32, "hard": 8}
    assert report["rejections_by_condition"] == {"gate": {"easy": 0, "hard": 8}}
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("RESET_BANK_ACCEPTANCE ")]
    assert json.loads(printed[-1].split(" ", 1)[1]) == report
    # The bank file keeps its keypoint field, all zero now; a bank without the field still loads.
    path = str(tmp_path / "bank.pt")
    term.buffer.save(path)
    loaded = StateBuffer(16, 3, torch.device("cpu"))
    loaded.load(path)
    assert loaded.keypoints.tolist() == [0] * 16
    blob = torch.load(path)
    del blob["keypoints"]
    torch.save(blob, path)
    loaded.load(path)
    assert loaded.tags.tolist() == term.buffer.tags.tolist()


def _pinch_term():
    import torch

    from uwlab_tasks.manager_based.manipulation.nist.mdp import grasp_starts

    term = object.__new__(grasp_starts.top_down_pinch)
    # Driver angle -> pad gap and fingertip depth, a made-up gripper: 80 mm open, closed at 0.8 rad.
    thetas = torch.linspace(0.0, 0.8, 9)
    term._gripper_table = (thetas, 0.080 - 0.1 * thetas, 0.010 * thetas / 0.8)
    return term


def _box_points(size, yaw, centre, n=4000, seed=0):
    """Points on the surface of a box lying flat, turned by ``yaw`` about the vertical."""
    import math
    import torch

    g = torch.Generator().manual_seed(seed)
    half = torch.tensor(size) / 2
    points = (torch.rand(n, 3, generator=g) * 2 - 1) * half
    face = torch.randint(3, (n,), generator=g)
    sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    points[torch.arange(n), face] = sign * half[face]
    corners = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    points = torch.cat([points, corners])
    c, s = math.cos(yaw), math.sin(yaw)
    rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ rot.T + torch.tensor(centre)


def test_top_down_pinch_closes_across_the_narrowest_width_of_any_part_as_it_lies():
    import math
    import torch

    term = _pinch_term()
    # A 50 x 16 x 10 mm bar lying on its wide face, turned by 37 degrees, and the same bar on its narrow face.
    wide = _box_points((0.050, 0.016, 0.010), math.radians(37.0), (0.4, 0.1, 0.005))
    narrow = _box_points((0.050, 0.010, 0.016), math.radians(-70.0), (0.5, -0.05, 0.008))
    closing, width, centre, lowest, highest = term.pinch_pose(torch.stack([wide, narrow]))
    assert torch.allclose(width, torch.tensor([0.016, 0.010]), atol=2e-4)
    assert torch.allclose(centre, torch.tensor([[0.4, 0.1], [0.5, -0.05]]), atol=2e-4)
    assert torch.allclose(lowest, torch.zeros(2), atol=1e-6)
    assert torch.allclose(highest, torch.tensor([0.010, 0.016]), atol=1e-6)
    # The closing direction is level and across the bar: at right angles to its long axis.
    for row, yaw in ((0, 37.0), (1, -70.0)):
        long_axis = torch.tensor([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        assert abs(float(closing[row] @ long_axis)) < math.sin(math.radians(0.6))
        assert math.isclose(float(closing[row].norm()), 1.0, abs_tol=1e-5)


def test_top_down_pinch_takes_a_round_part_from_any_side():
    import math
    import torch

    term = _pinch_term()
    angle = torch.linspace(0, 2 * math.pi, 721)[:-1]
    ring = torch.stack([0.02 * torch.cos(angle), 0.02 * torch.sin(angle), torch.zeros_like(angle)], dim=1)
    disc = torch.cat([ring, ring + torch.tensor([0.0, 0.0, 0.012])])
    torch.manual_seed(0)
    closing, width, centre, _, _ = term.pinch_pose(disc.expand(256, -1, -1))
    assert torch.allclose(width, torch.full((256,), 0.04), atol=1e-4)
    assert torch.allclose(centre, torch.zeros(256, 2), atol=1e-4)
    heading = torch.rad2deg(torch.atan2(closing[:, 1], closing[:, 0])).remainder(180.0)
    assert len(torch.unique((heading / 5).round())) > 20  # spread over the half turn, not one fixed direction


def test_gripper_table_gives_the_angle_for_a_gap_and_the_fingertip_depth():
    import torch

    term = _pinch_term()
    theta = term._theta_for_gap(torch.tensor([0.080, 0.040, 0.016, 0.0]))
    assert torch.allclose(theta, torch.tensor([0.0, 0.4, 0.64, 0.8]))
    assert torch.allclose(term._theta_for_gap(torch.tensor([0.2])), torch.tensor([0.0]))  # wider than open: open
    assert torch.allclose(term._fingertip_depth(torch.tensor([0.0, 0.4, 0.64])), torch.tensor([0.0, 0.005, 0.008]))


def _near_touch_world(part_offset=0.004, half_width=0.006):
    """A one-dimensional gripper: pads at +-(0.04 - 0.05 theta) along x about the hand, a part between them."""
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import grasp_starts

    n = 6
    world = SimpleNamespace(
        hand=torch.zeros(n),
        part=torch.full((n,), part_offset),
        theta=torch.zeros(n),
        half=half_width,
    )

    def clearance(env, env_ids):
        pad = 0.04 - 0.05 * world.theta
        first = (world.hand + pad) - (world.part + world.half)  # the pad on the +x side
        second = (world.part - world.half) - (world.hand - pad)
        return torch.stack([first, second], dim=1)[env_ids]

    clearance.closing_axis = lambda env_ids: torch.tensor([[1.0, 0.0, 0.0]]).expand(len(env_ids), 3)
    term = object.__new__(grasp_starts.touch_grasp)
    term.clearance = clearance
    term.solver = object()
    term._driver_limits = lambda: (0.0, 0.8)
    term._set_fingers = lambda env, env_ids, theta: world.theta.__setitem__(env_ids, theta)
    term._ee_pose = lambda env_ids: (torch.stack([world.hand, torch.zeros(n), torch.zeros(n)], 1)[env_ids], None)
    term._solve_ik = lambda env_ids, pos, quat, iterations: world.hand.__setitem__(env_ids, pos[:, 0])

    class PartData:
        @property
        def root_state_w(self):
            return torch.stack([world.part] + [torch.zeros(n)] * 12, dim=1)

    def write(pose, env_ids):
        world.part[env_ids] = pose[:, 0]

    term.held = SimpleNamespace(data=PartData(), write_root_pose_to_sim=write)
    for name in ("accepted", "last_theta"):
        setattr(term, name, torch.zeros(n, dtype=torch.bool if name == "accepted" else torch.float))
    term.last_clearance = torch.zeros(n, 2)
    return term, world, clearance


def test_touch_grasp_centres_the_part_and_leaves_the_set_gap(monkeypatch):
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import grasp_starts

    monkeypatch.setattr(grasp_starts.wp, "to_torch", lambda x: x)
    env = SimpleNamespace(num_envs=6, device="cpu")
    ids = torch.arange(6)
    for centre_by in ("hand", "part"):
        term, world, clearance = _near_touch_world()
        term(env, ids, None, None, None, {}, gap_range=(0.001, 0.002), centre_by=centre_by)
        clear = clearance(env, ids)
        total = clear.sum(dim=1)
        assert term.accepted.all()
        assert ((total >= 0.001 - 1e-5) & (total <= 0.002 + 1e-5)).all()
        assert (clear[:, 0] - clear[:, 1]).abs().max() < 1e-5  # the same gap on both sides
        # The part started 4 mm off centre: the hand went to it, or it was brought to the hand.
        moved = world.hand if centre_by == "hand" else world.part
        still = world.part if centre_by == "hand" else world.hand
        assert torch.allclose(moved, torch.full((6,), 0.004 if centre_by == "hand" else 0.0), atol=1e-5)
        assert torch.allclose(still, torch.full((6,), 0.004 if centre_by == "hand" else 0.0), atol=1e-5)
        assert torch.allclose(term.last_clearance, clear)


def test_touch_grasp_rejects_a_part_that_is_not_between_the_pads(monkeypatch):
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import grasp_starts

    monkeypatch.setattr(grasp_starts.wp, "to_torch", lambda x: x)
    term, world, clearance = _near_touch_world()
    # Fully closed (0.8 rad) the pads meet at the hand's centre; a part 0.2 m away is never reached.
    world.part[:3] = 0.2

    def far(env, env_ids):
        clear = clearance(env, env_ids)
        return torch.where((world.part[env_ids] > 0.1).unsqueeze(1), torch.full_like(clear, 0.15), clear)

    far.closing_axis = clearance.closing_axis
    term.clearance = far
    term(SimpleNamespace(num_envs=6, device="cpu"), torch.arange(6), None, None, None, {}, gap_range=(0.001, 0.002))
    assert term.accepted.tolist() == [False] * 3 + [True] * 3


def test_start_gates_judge_each_candidate_by_the_steps_of_its_own_family():
    import torch
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import events, grasp_starts

    def placed(pos_error, rot_error):
        step = object.__new__(events.reset_ee_pose_uniform)
        step.ik_pos_error, step.ik_rot_error = torch.tensor(pos_error), torch.tensor(rot_error)
        return SimpleNamespace(func=step)

    judged = SimpleNamespace(func=SimpleNamespace(accepted=torch.tensor([True, False, False, True])))
    chooser = SimpleNamespace(
        names=["held", "at_rest"],
        term_samples=torch.tensor([0, 0, 1, 1]),
        strategies={
            "held": [placed([0.0001, 0.0001, 0.5, 0.5], [0.0, 0.1, 0.0, 0.0])],
            "at_rest": [
                SimpleNamespace(func=lambda *a, **k: None),
                judged,
                placed([0.5, 0.5, 0.0001, 0.01], [0.0] * 4),
            ],
        },
    )
    bank = SimpleNamespace(cfg=SimpleNamespace(params={"reset_term": SimpleNamespace(func=chooser)}))
    env = SimpleNamespace(
        device="cpu", event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=bank))
    )
    ids = torch.arange(4)
    # Only the at-rest family has a step that judges its own result; its first candidate (index 2) was infeasible.
    assert grasp_starts.start_pose_feasible(env, ids).tolist() == [True, True, False, True]
    # A hand is judged by its own family's placement: 0.1 rad off (index 1) and 10 mm off (index 3) fail.
    assert grasp_starts.hand_reached_target(env, ids).tolist() == [True, False, True, False]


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
