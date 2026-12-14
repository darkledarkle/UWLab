# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rectangular-peg insertion variant for the partial-observability (POMDP) study."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp as v2_mdp
from .assembly_keypoints import RECTANGULAR_PEG_16MM, RECTANGULAR_PEG_16MM_BOARD
from .env_cfg import (
    _UR7E_ARM_JOINTS,
    _UR7E_EE_BODY,
    GRIPPER_GRASP_OFFSET,
    ROD_AIR_RANGE,
    UR7E_GRIPPER_COUPLING,
)
from .factory_profiles import RECTANGULAR_PEG_16MM_PROFILE
from .rectangular_peg_env_cfg import NISTRectangularPeg16RelOSCSim2RealEnvCfg, RectangularPeg16EventsCfg
from .task_board_env_cfg import make_task_board_reset_positioning

FULL_GRAVITY = (0.0, 0.0, -9.81)  # [m/s^2]
SGS_TARGET = 0.66

# Policy rate. Physics stays at 100 Hz; the policy acts every CONTROL_DECIMATION ticks (the published recipe uses 10).
CONTROL_DECIMATION = 5  # 20 Hz
# Robotiq driver angle [rad] the fingers open past the calibrated touch angle (larger angle = more closed).
# Estimated as about 0.8 mm of total pad clearance; not yet measured in simulation.
GRASP_CLEARANCE_THETA = 0.008
GRASP_START_THETA = RECTANGULAR_PEG_16MM.grasp_touch_theta_newton - GRASP_CLEARANCE_THETA


# Families that place the peg first and then bring the hand to it.
HAND_TO_PEG_FAMILIES = ("grasp_asset_in_air", "start_assembled")

# start_random: reorientation starts. The peg is low over the board area at any orientation and sits crooked in the hand.
RANDOM_PEG_RANGE = {
    "x": ROD_AIR_RANGE["x"],
    "y": ROD_AIR_RANGE["y"],
    "z": (0.015, 0.15),
    "roll": (-math.pi / 2, math.pi / 2),
    "pitch": (-math.pi / 2, math.pi / 2),
    "yaw": (-math.pi, math.pi),
}
# Hand pose in the peg's grasp frame (z along the peg away from its tip, y across the pads, x along the pad width).
RANDOM_HAND_RANGE = {
    "x": (-0.005, 0.005),
    "z": (-0.025, 0.005),  # from the nominal grasp toward the middle of the peg
    "pitch": (-0.5, 0.5),  # peg tilted between the pads
}

# start_pickup: the peg is dropped over the board area and left where it comes to rest, on the board or the table.
PICKUP_UPRIGHT_FRACTION = 0.25  # share stood up on its tip where it came to rest
PICKUP_DROP_RANGE = {
    "x": ROD_AIR_RANGE["x"],
    "y": ROD_AIR_RANGE["y"],
    "z": (0.095, 0.12),  # clears the board at any orientation
    "roll": (-math.pi, math.pi),
    "pitch": (-math.pi, math.pi),
    "yaw": (-math.pi, math.pi),
}
# Bounding box of the peg in its own frame (tip at the origin): lower and upper corner [m].
PEG_BOX = ((-0.008, -0.005, 0.0), (0.008, 0.005, 0.05))
# Arm joints while the peg falls: straight up, clear of the table.
PICKUP_PARK_ARM_JOINTS = (0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0, 0.0)
PICKUP_SETTLE_TIME_S = 1.0
# A standing peg: hand on its grasp frame, up to 1 cm higher, fingers just clear.
PICKUP_UPRIGHT_HAND_RANGE = {"z": (0.0, 0.01)}
# A lying peg: hand pointing down, hovering over the grasp point with the fingers open (world axes).
PICKUP_HOVER_HAND_RANGE = {
    "x": (-0.03, 0.03),
    "y": (-0.03, 0.03),
    "z": (0.04, 0.10),
    "pitch": (math.pi / 2 - 0.3, math.pi / 2 + 0.3),
    "yaw": (-math.pi, math.pi),
}
PICKUP_HOVER_THETA = 0.0  # fully open


def _make_reset_positioning() -> EventTerm:
    """Published reset families with the hand squared up to the peg and the fingers just clear of its faces."""
    term = make_task_board_reset_positioning(
        assembly_profile=RECTANGULAR_PEG_16MM_PROFILE,
        assembly_fraction_range=(0.0, 1.5),
        held_geom=RECTANGULAR_PEG_16MM,
        hover_anchor_offset=RECTANGULAR_PEG_16MM_BOARD.assembled_offset,
        grasp_theta_range=(GRASP_START_THETA, GRASP_START_THETA),
    )
    # The published families aim the hand at the peg in world axes, which only fits a wide-open gripper.
    strategies = term.params["reset_term"].params["strategies"]
    for family in HAND_TO_PEG_FAMILIES:
        chain = strategies[family]
        index = next(i for i, step in enumerate(chain) if step.func is v2_mdp.reset_ee_pose_uniform)
        chain[index] = EventTerm(
            func=v2_mdp.reset_ee_pose_on_held_grasp,
            mode="reset",
            params={
                "robot_ik_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
                "held_asset_cfg": SceneEntityCfg("rod"),
                "held_asset_graspable_offset": RECTANGULAR_PEG_16MM.grasp_offset,
                "gripper_grasp_offset": GRIPPER_GRASP_OFFSET,
                "ik_iterations": 25,
            },
        )
    hand_on_peg = strategies["grasp_asset_in_air"][1]
    strategies["start_random"] = [
        EventTerm(
            func=v2_mdp.reset_object_pose_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("rod"),
                "support_cfg": SceneEntityCfg("ur5_metal_support"),
                "pose_range": RANDOM_PEG_RANGE,
                "bottom_offset": (0.0, 0.0, 0.0),
                "symmetry_id": RECTANGULAR_PEG_16MM.symmetry_id,
            },
        ),
        hand_on_peg.replace(params={**hand_on_peg.params, "pose_range": RANDOM_HAND_RANGE}),
        strategies["grasp_asset_in_air"][2],
    ]
    arm_ik = SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY)
    # Rejects a peg that did not come to rest (the settle step parks it high above the scene).
    term.params["acceptance_conditions"]["held_object_in_workspace"] = v2_mdp.held_object_in_workspace
    strategies["start_pickup"] = [
        EventTerm(
            func=v2_mdp.reset_object_pose_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("rod"),
                "support_cfg": SceneEntityCfg("ur5_metal_support"),
                "pose_range": PICKUP_DROP_RANGE,
            },
        ),
        EventTerm(
            func=v2_mdp.settle_object_under_gravity,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("rod"),
                "support_cfg": SceneEntityCfg("ur5_metal_support"),
                "robot_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS),
                "park_joint_pos": PICKUP_PARK_ARM_JOINTS,
                "object_box": PEG_BOX,
                "reset_assets": tuple(term.params["reset_assets"]),
                "upright_fraction": PICKUP_UPRIGHT_FRACTION,
                "settle_time_s": PICKUP_SETTLE_TIME_S,
            },
        ),
        EventTerm(
            func=v2_mdp.reset_ee_pose_for_pickup,
            mode="reset",
            params={
                "robot_ik_cfg": arm_ik,
                "pose_range": PICKUP_HOVER_HAND_RANGE,
                "held_asset_cfg": SceneEntityCfg("rod"),
                "held_asset_graspable_offset": RECTANGULAR_PEG_16MM.grasp_offset,
                "gripper_grasp_offset": GRIPPER_GRASP_OFFSET,
                "upright_pose_range": PICKUP_UPRIGHT_HAND_RANGE,
                "gripper_coupling": UR7E_GRIPPER_COUPLING,
                "upright_theta": GRASP_START_THETA,
                "hover_theta": PICKUP_HOVER_THETA,
            },
        ),
    ]
    return term


@configclass
class RectangularPeg16PomdpEventsCfg(RectangularPeg16EventsCfg):
    """Published reset families, all starting with the fingers just clear of the peg faces."""

    reset_positioning = _make_reset_positioning()


@configclass
class NISTRectangularPeg16PomdpEnvCfg(NISTRectangularPeg16RelOSCSim2RealEnvCfg):
    """Published rectangular-peg recipe at full gravity with pre-shaped grasps."""

    events: RectangularPeg16PomdpEventsCfg = RectangularPeg16PomdpEventsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # No gravity curriculum: the reset event writes full gravity to every world.
        self.curriculum.gravity = None
        self.events.variable_gravity.params["gravity_distribution_params"] = (FULL_GRAVITY, FULL_GRAVITY)
        # Sample reset states whose success rate is near this value most often.
        self.events.reset_positioning.params["sgs_target"] = SGS_TARGET
        # 20 Hz policy. The reward manager multiplies every weight by the policy step, so per-second penalties are
        # unchanged; the two one-off terms (success, failure) are scaled back up to pay what they pay at 10 Hz.
        per_step = self.decimation / CONTROL_DECIMATION
        self.decimation = CONTROL_DECIMATION
        self.sim.render_interval = CONTROL_DECIMATION
        self.rewards.success_reward.weight *= per_step
        self.rewards.fail.weight *= per_step
