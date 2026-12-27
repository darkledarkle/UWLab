# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared NIST reset ranges, the three-family reset-strategy builder and the five families ordered by skill."""

import copy
import math
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

from . import mdp as v2_mdp
from .assembly_keypoints import NIST_BOARD, ROD_16MM, Offset
from .factory_profiles import ROD_INSERT_PROFILE

if TYPE_CHECKING:
    from .utils import AssemblyProfileCfg

NIST_BOARD_ANYWHERE_RANGE = {
    "x": (0.3, 0.55),
    "y": (-0.1, 0.3),
    "z": (0.0, 0.0),
    "roll": (0.0, 0.0),
    "pitch": (0.0, 0.0),
    "yaw": (-math.pi, math.pi),
}

NIST_BOARD_SIM2REAL_RANGE = {
    **NIST_BOARD_ANYWHERE_RANGE,
    "yaw": (math.pi - math.pi / 12, math.pi + math.pi / 12),
}

# UR7e arm joints + the calibrated TCP body used as the IK target.
_UR7E_ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
_UR7E_EE_BODY = "robotiq_fingertip_centered"

ROD_ASSEMBLY_FRACTION_RANGE = (0.0, 1.1)

ROD_AIR_RANGE = {
    "x": (0.3, 0.55),
    "y": (-0.1, 0.3),
    "z": (0.10, 0.30),
    "roll": (-0.5, 0.5),
    "pitch": (-0.5, 0.5),
    "yaw": (-math.pi, math.pi),
}

GRASP_POSE_RANGE = {
    "x": (-0.005, 0.005),
    "y": (-0.005, 0.005),
    "z": (-0.005, 0.005),
    "roll": (0.0, 0.0),
    "pitch": (math.pi / 2 - 0.3, math.pi / 2 + 0.3),
    "yaw": (-math.pi, math.pi),
}

UR7E_GRIPPER_COUPLING = {
    "finger_joint": 1.0,
    "right_outer_knuckle_joint": 1.0,
    "left_inner_knuckle_joint": 1.0,
    "right_inner_knuckle_joint": -1.0,
    "right_inner_finger_knuckle_joint": 1.0,
    "left_inner_finger_knuckle_joint": 1.0,
}

GRIPPER_GRASP_OFFSET = Offset(quat=(0.0, -0.7071068, 0.0, 0.7071068))

GRASPED_HOVER_POSE_RANGE = {
    "x": (-0.005, 0.005),
    "y": (-0.005, 0.005),
    "z": (0.07, 0.08),
    "roll": (0.0, 0.0),
    "pitch": (math.pi / 2 - 0.3, math.pi / 2 + 0.3),
    "yaw": (-math.pi, math.pi),
}

# In-hand jitter when teleporting the held asset into the gripper ({} = perfectly centered).
HELD_ASSET_INHAND_RANGE: dict = {}

# The skill families (make_skill_reset_positioning). Bodies of the gripper that carry its two pads.
UR7E_PAD_BODIES = ["left_inner_finger", "right_inner_finger"]
# Held families: the pads start touching the part, this total gap [m] short of pressing on it. The gripper action
# starts these with its target at the close command (mdp.starts_holding_part), so the part is held from the first step.
TOUCH_GAP_RANGE = (0.00002, 0.00008)
# start_grasped and start_in_air: where the hand holds the part, drawn in the hand's grasp frame (x across the pads'
# width, y the closing direction, z from the fingertips to the wrist) about the part's grasp frame. These three keep
# the part's faces flat on the pads; a turn about x or z would put the pads on its edges.
HELD_GRASP_JITTER = {"x": (-0.005, 0.005), "z": (-0.005, 0.005), "pitch": (-math.radians(5.0), math.radians(5.0))}
# At-rest families: the part is dropped over the box the board's centre is drawn in, at any orientation, from a
# height [m] over the support plate that clears the board, and left where it comes to rest.
AT_REST_DROP_RANGE = {
    "x": NIST_BOARD_ANYWHERE_RANGE["x"],
    "y": NIST_BOARD_ANYWHERE_RANGE["y"],
    "z": (0.095, 0.12),
    "roll": (-math.pi, math.pi),
    "pitch": (-math.pi, math.pi),
    "yaw": (-math.pi, math.pi),
}
# The drop runs until the part is at rest, at most this long [s]; it must then lie on one of these surfaces alone.
AT_REST_SETTLE_TIME_S = 3.0
AT_REST_SURFACES = ("nistboard", "table")
# Arm joints while the part falls: straight up, clear of the table.
AT_REST_PARK_ARM_JOINTS = (0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0, 0.0)
# start_at_grasp: the hand at the top-down pinch, moved by up to this [m] in x and y and turned by up to this [rad];
# the fingers anywhere between fully open and this far [m] off the part on the nearer side.
AT_GRASP_XY_JITTER = 0.005
AT_GRASP_YAW_JITTER = math.radians(10.0)
AT_GRASP_FINGER_CLEARANCE = 0.0015
# start_reach: that pinch raised by a height from this range [m], moved by up to this [m] in x and y and turned by up
# to this [rad]; the fingers at any opening.
REACH_RAISE_RANGE = (0.0, 0.11)
REACH_XY_JITTER = 0.02
REACH_YAW_JITTER = math.radians(30.0)
# Iterations of every hand placement in the skill families: enough for the acceptance check on the hand's arrival.
SKILL_IK_ITERATIONS = 30


def make_reset_positioning(
    rod_air_range: dict | None = None,
    grasp_pose_range: dict | None = None,
    grasp_air_pose_range: dict | None = None,
    grasp_assembled_pose_range: dict | None = None,
    grasped_hover_pose_range: dict | None = None,
    held_asset_inhand_range: dict | None = None,
    assembly_profile: "AssemblyProfileCfg | None" = None,
    assembly_fraction_range: tuple[float, float] | None = None,
    held_grasp_anchor_offset: Offset | None = None,
    held_align_offset: Offset | None = None,
    held_graspable_offset: Offset | None = None,
    hover_anchor_offset: Offset | None = None,
    gripper_grasp_offset: Offset | None = None,
    held_symmetry_id: str = "nist_rod",
    fixed_asset_cfg: SceneEntityCfg | None = None,
    grasped_theta_range: tuple[float, float] | None = None,
    grasp_theta_range: tuple[float, float] | None = None,
) -> EventTerm:
    """Mix in-air, assembled and grasped reset strategies with equal probability.

    Return a fresh event config to avoid shared mutable state. Each strategy closes
    the gripper before collision checks. Geometry and pose overrides support each
    task's grasp frames, approach cones and assembly profile.
    """
    rod_air_range = rod_air_range if rod_air_range is not None else ROD_AIR_RANGE
    grasp_pose_range = grasp_pose_range if grasp_pose_range is not None else GRASP_POSE_RANGE
    grasp_air_pose_range = grasp_air_pose_range if grasp_air_pose_range is not None else grasp_pose_range
    grasp_assembled_pose_range = (
        grasp_assembled_pose_range if grasp_assembled_pose_range is not None else grasp_pose_range
    )
    grasped_hover_pose_range = (
        grasped_hover_pose_range if grasped_hover_pose_range is not None else GRASPED_HOVER_POSE_RANGE
    )
    held_asset_inhand_range = (
        held_asset_inhand_range if held_asset_inhand_range is not None else HELD_ASSET_INHAND_RANGE
    )
    assembly_profile = assembly_profile if assembly_profile is not None else ROD_INSERT_PROFILE
    assembly_fraction_range = (
        assembly_fraction_range if assembly_fraction_range is not None else ROD_ASSEMBLY_FRACTION_RANGE
    )
    held_grasp_anchor_offset = (
        held_grasp_anchor_offset if held_grasp_anchor_offset is not None else ROD_16MM.grasp_offset
    )
    held_align_offset = held_align_offset if held_align_offset is not None else ROD_16MM.assembled_offset
    held_graspable_offset = held_graspable_offset if held_graspable_offset is not None else ROD_16MM.grasp_offset
    hover_anchor_offset = hover_anchor_offset if hover_anchor_offset is not None else NIST_BOARD.assembled_offset
    gripper_grasp_offset = gripper_grasp_offset if gripper_grasp_offset is not None else GRIPPER_GRASP_OFFSET
    fixed_asset_cfg = fixed_asset_cfg if fixed_asset_cfg is not None else SceneEntityCfg("nistboard")
    arm_ik = SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY)
    grasp_close = EventTerm(
        func=v2_mdp.grasp_held_asset,
        mode="reset",
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "gripper_coupling": UR7E_GRIPPER_COUPLING,
        },
    )
    # Every family starts at this driver-angle range instead of a uniformly random aperture.
    if grasp_theta_range is not None:
        grasp_close.params["theta_range"] = tuple(grasp_theta_range)
    # start_grasped may close from the calibrated touch aperture instead (ObjectGeometryCfg.grasp_start_at_touch).
    grasp_close_grasped = grasp_close
    if grasped_theta_range is not None:
        grasp_close_grasped = EventTerm(
            func=v2_mdp.grasp_held_asset,
            mode="reset",
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "gripper_coupling": UR7E_GRIPPER_COUPLING,
                "theta_range": tuple(grasped_theta_range),
            },
        )
    return EventTerm(
        func=v2_mdp.reset_strategy_chooser,
        mode="reset",
        params={
            "strategies": {
                "grasp_asset_in_air": [
                    EventTerm(
                        func=v2_mdp.reset_object_pose_uniform,
                        mode="reset",
                        params={
                            "asset_cfg": SceneEntityCfg("rod"),
                            "support_cfg": SceneEntityCfg("ur5_metal_support"),
                            "pose_range": rod_air_range,
                            "bottom_offset": (0.0, 0.0, 0.0),
                            "symmetry_id": held_symmetry_id,
                        },
                    ),
                    EventTerm(
                        func=v2_mdp.reset_ee_pose_uniform,
                        mode="reset",
                        params={
                            "robot_ik_cfg": arm_ik,
                            "pose_range": grasp_air_pose_range,
                            "anchor_cfg": SceneEntityCfg("rod"),
                            "anchor_offset": held_grasp_anchor_offset,
                            "ik_iterations": 15,
                        },
                    ),
                    grasp_close,
                ],
                # held asset placed along the assembly profile, then IK the gripper onto it
                "start_assembled": [
                    EventTerm(
                        func=v2_mdp.reset_held_asset_on_fixed_asset,
                        mode="reset",
                        params={
                            "assembly_profile": assembly_profile,
                            "held_asset_align_offset": held_align_offset,
                            "assembly_fraction_range": assembly_fraction_range,
                            "fixed_asset_cfg": fixed_asset_cfg,
                            "held_asset_cfg": SceneEntityCfg("rod"),
                            "symmetry_id": held_symmetry_id,
                        },
                    ),
                    EventTerm(
                        func=v2_mdp.reset_ee_pose_uniform,
                        mode="reset",
                        params={
                            "robot_ik_cfg": arm_ik,
                            "pose_range": grasp_assembled_pose_range,
                            "anchor_cfg": SceneEntityCfg("rod"),
                            "anchor_offset": held_grasp_anchor_offset,
                            "ik_iterations": 25,
                        },
                    ),
                    grasp_close,
                ],
                # IK the gripper to hover above the mate point, then teleport the held asset into it
                "start_grasped": [
                    EventTerm(
                        func=v2_mdp.reset_ee_pose_uniform,
                        mode="reset",
                        params={
                            "robot_ik_cfg": arm_ik,
                            "pose_range": grasped_hover_pose_range,
                            "anchor_cfg": fixed_asset_cfg,
                            "anchor_offset": hover_anchor_offset,
                            "ik_iterations": 10,
                        },
                    ),
                    EventTerm(
                        func=v2_mdp.reset_held_asset_in_gripper,
                        mode="reset",
                        params={
                            "holding_body_cfg": SceneEntityCfg("robot", body_names=_UR7E_EE_BODY),
                            "held_asset_cfg": SceneEntityCfg("rod"),
                            "held_asset_graspable_offset": held_graspable_offset,
                            "gripper_grasp_offset": gripper_grasp_offset,
                            "held_asset_inhand_range": held_asset_inhand_range,
                            "symmetry_id": held_symmetry_id,
                        },
                    ),
                    grasp_close_grasped,
                ],
            },
        },
    )


def make_skill_reset_positioning(
    touch_gap_range: tuple[float, float] = TOUCH_GAP_RANGE,
    reset_assets: tuple[str, ...] = ("robot", "rod", "nistboard"),
    drop_range: dict | None = None,
    ik_iterations: int = SKILL_IK_ITERATIONS,
    in_air: str = "in_hand",
    in_air_max_tilt: float | None = None,
    grasp_jitter: dict | None = None,
    rest_surfaces: tuple[str, ...] = AT_REST_SURFACES,
    **published_kwargs,
) -> EventTerm:
    """Mix five reset families, named by the skill an episode starts at, with equal probability.

    Three are the published families (:func:`make_reset_positioning`, which takes ``published_kwargs``) with one
    change: instead of a random opening the fingers start touching the part, ``touch_gap_range`` [m] short of pressing
    on it (:class:`~.mdp.grasp_starts.touch_grasp`); a gripper action that asks :func:`~.mdp.starts_holding_part`
    drives them closed from the reset. ``start_assembled`` starts at inserting, ``start_grasped`` at
    bringing the part to its place, ``start_in_air`` (published as ``grasp_asset_in_air``, here with the part
    placed into the hand) at bringing it from anywhere over the table.

    The published families place the part by a random element of its symmetry group before the hand goes to its grasp
    frame, which for a grasp frame off the part's centre puts the hand on the other end in half of the starts. Here
    part and hand are placed without it, and the part is relabelled by a random element afterwards
    (:func:`~.mdp.relabel_by_symmetry`): the hand is always on the grasp frame's end, every equivalent root pose
    still occurs.

    Where a part is placed into the hand (``start_grasped`` and the in-hand ``start_in_air``) the hold varies by
    ``grasp_jitter`` (default :data:`HELD_GRASP_JITTER`; ``{}`` for none), so the part is not always held at one
    point: see ``grasp_frame_range`` of :func:`~.mdp.reset_held_asset_in_gripper`.

    ``in_air`` chooses how ``start_in_air`` pairs hand and part. ``"in_hand"``: the hand is drawn in the published
    world box with the published hand tilt and the part is placed into it on its grasp frame, as in
    ``start_grasped``, so it is held squarely. ``"published"``: the part is drawn in the box and the hand aimed at
    its grasp frame in world axes, so the hand is askew to the part by up to their two tilts and closing turns the
    part in the pads, which drops it in a good share of starts under full gravity; ``in_air_max_tilt`` [rad] rejects
    the starts where the hand is askew by more.

    Two start with the part at rest, dropped over ``drop_range`` and kept where it settles if it then lies on one of
    ``rest_surfaces`` alone, not propped between two or hanging over an edge
    (:class:`~.mdp.grasp_starts.top_down_pinch`): ``start_at_grasp`` with the hand at a top-down pinch and the fingers
    open around the part, ``start_reach`` with the hand above and beside it at any opening.

    The families use what every task already supplies (the part, its grasp frame, the assembly profile, the symmetry
    group) and the part's collision mesh; nothing is specific to one part.
    """
    term = make_reset_positioning(**published_kwargs)
    published = term.params["strategies"]
    arm_ik = SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY)
    gripper_grasp_offset = published_kwargs.get("gripper_grasp_offset") or GRIPPER_GRASP_OFFSET

    held_grasp_offset = published["start_grasped"][1].params["held_asset_graspable_offset"]

    grasp_jitter = HELD_GRASP_JITTER if grasp_jitter is None else grasp_jitter

    def held(chain: list, centre_by: str, max_tilt: float | None = None) -> list:
        """A published chain that relabels the part by its symmetry last, and closes the fingers until they touch."""
        steps = list(chain[:-1])
        symmetry_id = None
        for step in steps:
            if step.func is v2_mdp.reset_held_asset_in_gripper:
                step.params["grasp_frame_range"] = dict(grasp_jitter)
            if step.func is v2_mdp.reset_ee_pose_uniform:
                step.params["ik_iterations"] = ik_iterations
            if step.params.get("symmetry_id") is not None:
                symmetry_id, step.params["symmetry_id"] = step.params["symmetry_id"], None
        if symmetry_id is not None:
            steps.append(
                EventTerm(
                    func=v2_mdp.relabel_by_symmetry,
                    mode="reset",
                    params={"asset_cfg": SceneEntityCfg("rod"), "symmetry_id": symmetry_id},
                )
            )
        tilt_cap = {}
        if max_tilt is not None:
            tilt_cap = {
                "max_tilt": max_tilt,
                "held_asset_grasp_offset": held_grasp_offset,
                "gripper_grasp_offset": gripper_grasp_offset,
            }
        near_touch = EventTerm(
            func=v2_mdp.touch_grasp,
            mode="reset",
            params={
                "robot_ik_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
                "pad_cfg": SceneEntityCfg("robot", body_names=UR7E_PAD_BODIES),
                "held_asset_cfg": SceneEntityCfg("rod"),
                "gripper_coupling": UR7E_GRIPPER_COUPLING,
                "gap_range": tuple(touch_gap_range),
                "centre_by": centre_by,
                **tilt_cap,
            },
        )
        return [*steps, near_touch]

    def at_rest(**pinch) -> list:
        """Drop the part, let it settle, and put the hand at (or near) the top-down pinch."""
        return [
            EventTerm(
                func=v2_mdp.reset_object_pose_uniform,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("rod"),
                    "support_cfg": SceneEntityCfg("ur5_metal_support"),
                    "pose_range": drop_range if drop_range is not None else AT_REST_DROP_RANGE,
                },
            ),
            EventTerm(
                func=v2_mdp.settle_object_under_gravity,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("rod"),
                    "support_cfg": SceneEntityCfg("ur5_metal_support"),
                    "robot_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS),
                    "park_joint_pos": AT_REST_PARK_ARM_JOINTS,
                    "reset_assets": tuple(reset_assets),
                    "settle_time_s": AT_REST_SETTLE_TIME_S,
                    "surface_names": tuple(rest_surfaces),
                },
            ),
            EventTerm(
                func=v2_mdp.top_down_pinch,
                mode="reset",
                params={
                    "robot_ik_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
                    "pad_cfg": SceneEntityCfg("robot", body_names=UR7E_PAD_BODIES),
                    "held_asset_cfg": SceneEntityCfg("rod"),
                    "gripper_grasp_offset": gripper_grasp_offset,
                    "gripper_coupling": UR7E_GRIPPER_COUPLING,
                    "ik_iterations": ik_iterations,
                    **pinch,
                },
            ),
        ]

    if in_air == "published":
        in_air_chain = held(published["grasp_asset_in_air"], "hand", in_air_max_tilt)
    elif in_air == "in_hand":
        part_step, hand_step = published["grasp_asset_in_air"][:2]
        hand_range = {k: hand_step.params["pose_range"].get(k, (0.0, 0.0)) for k in ("roll", "pitch", "yaw")}
        hand_in_box = EventTerm(
            func=v2_mdp.reset_ee_pose_uniform,
            mode="reset",
            params={
                "robot_ik_cfg": arm_ik,
                "pose_range": {**{k: part_step.params["pose_range"][k] for k in ("x", "y", "z")}, **hand_range},
                "anchor_cfg": part_step.params["support_cfg"],
            },
        )
        in_air_chain = held([hand_in_box, copy.deepcopy(published["start_grasped"][1]), None], "part")
    else:
        raise ValueError(f"in_air must be 'published' or 'in_hand', got {in_air!r}")
    term.params["strategies"] = {
        "start_assembled": held(published["start_assembled"], "hand"),
        "start_grasped": held(published["start_grasped"], "part"),
        "start_in_air": in_air_chain,
        "start_at_grasp": at_rest(
            xy_jitter=AT_GRASP_XY_JITTER,
            yaw_jitter=AT_GRASP_YAW_JITTER,
            fingers="clear",
            finger_clearance=AT_GRASP_FINGER_CLEARANCE,
        ),
        "start_reach": at_rest(
            xy_jitter=REACH_XY_JITTER, yaw_jitter=REACH_YAW_JITTER, raise_range=REACH_RAISE_RANGE, fingers="any"
        ),
    }
    return term
