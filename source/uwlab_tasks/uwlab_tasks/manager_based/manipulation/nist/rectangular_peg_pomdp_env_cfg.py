# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rectangular-peg insertion variant for the partial-observability (POMDP) study."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import JointWrenchSensorCfg
from isaaclab.utils import configclass

from . import mdp as v2_mdp
from .assembly_keypoints import (
    RECTANGULAR_PEG_16MM,
    RECTANGULAR_PEG_16MM_BOARD,
    RECTANGULAR_PEG_16MM_NARROW_FACE_GRASP,
    RECTANGULAR_PEG_16MM_NARROW_FACE_TOUCH_THETA,
    RECTANGULAR_PEG_16MM_WIDE_FACE_GRASP,
)
from .env_cfg import (
    _UR7E_ARM_JOINTS,
    _UR7E_EE_BODY,
    GRIPPER_GRASP_OFFSET,
    ROD_AIR_RANGE,
    UR7E_GRIPPER_COUPLING,
)
from .factory_profiles import RECTANGULAR_PEG_16MM_PROFILE
from .rectangular_peg_env_cfg import NISTRectangularPeg16RelOSCSim2RealEnvCfg, RectangularPeg16EventsCfg
from .rel_osc_env_cfg import Sim2RealObservationsCfg
from .task_board_env_cfg import make_task_board_reset_positioning

FULL_GRAVITY = (0.0, 0.0, -9.81)  # [m/s^2]
SGS_TARGET = 0.66

# Policy rate. Physics stays at 100 Hz; the policy acts every CONTROL_DECIMATION ticks (the published recipe uses 10).
CONTROL_DECIMATION = 5  # 20 Hz
# Solid stainless steel at the peg's 15.7 x 9.8 x 50 mm; the base task's 0.019 kg is about a third of that.
PEG_MASS = 0.061  # kg, randomized by +-30 percent per environment
from .task_board_env_cfg import make_task_board_mass_randomization

EPISODE_LENGTH_S = 14.0  # as AlphaNIST; the published task runs 16 s
# Robotiq driver angle [rad] the closed-start families begin at: the calibrated angle where the pads touch the peg.
GRASP_START_THETA = RECTANGULAR_PEG_16MM.grasp_touch_theta_newton

# Ways the hand holds the peg, one per kind of face: grasp frame on the peg, driver angle [rad] that touches there.
GRASP_KEYPOINTS = {
    "end": (RECTANGULAR_PEG_16MM.grasp_offset, GRASP_START_THETA),  # hand along the peg, pads on the wide faces
    "wide_face": (RECTANGULAR_PEG_16MM_WIDE_FACE_GRASP, GRASP_START_THETA),  # hand square to the peg
    "narrow_face": (RECTANGULAR_PEG_16MM_NARROW_FACE_GRASP, RECTANGULAR_PEG_16MM_NARROW_FACE_TOUCH_THETA),
}
# Share of each keypoint among the banked states of the two in-air families; the other families use "end" only.
GRASP_KEYPOINT_SHARES = {
    "grasp_asset_in_air": {"end": 1 / 2, "wide_face": 1 / 4, "narrow_face": 1 / 4},
    "start_random": {"end": 1 / 3, "wide_face": 1 / 3, "narrow_face": 1 / 3},
}

# Furthest the peg leans from tip-down in the two in-air families [rad]. It leans so the grasped keypoint is on top.
IN_AIR_MAX_TILT = math.radians(45.0)
RANDOM_MAX_TILT = math.radians(70.0)
# grasp_asset_in_air: where the peg's tip goes; the keypoint step sets its orientation.
IN_AIR_PEG_RANGE = {key: ROD_AIR_RANGE[key] for key in ("x", "y", "z")}
# start_random: reorientation starts. The peg is low over the board area, leans further and sits crooked in the hand.
RANDOM_PEG_RANGE = {
    "x": ROD_AIR_RANGE["x"],
    "y": ROD_AIR_RANGE["y"],
    "z": (0.015, 0.15),
}
# Hand pose in the peg's grasp frame (z along the peg away from its tip, y across the pads, x along the pad width).
RANDOM_HAND_RANGE = {
    "x": (-0.005, 0.005),
    "z": (-0.005, 0.005),  # deeper than 5 mm puts the peg's top end into the finger linkage
    "pitch": (-0.5, 0.5),  # peg tilted between the pads
}

# Leaving the workspace with the peg costs this many times the published failure penalty, so that carrying the peg
# out is never the cheap way to end an episode the policy cannot solve.
FAIL_PENALTY_SCALE = 5.0

# start_pickup: the peg is dropped over the board area and left where it comes to rest, on the board or the table.
PICKUP_UPRIGHT_FRACTION = 0.0  # every pickup start leaves the peg lying where it came to rest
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
# A standing peg: hand on its grasp frame, up to 1 cm higher, fingers at the touch angle.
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

# Wrist force/torque sensor model, fitted to recordings of the real UR7e flange sensor (2026-11-02).
WRIST_FORCE_NOISE = {"white_std": 0.05, "bias_std": 0.2, "drift_std": 0.01, "clip": (-50.0, 50.0)}  # [N], [N/s]
WRIST_TORQUE_NOISE = {"white_std": 0.002, "bias_std": 0.02, "drift_std": 0.002, "clip": (-10.0, 10.0)}  # [N m]
WRIST_GAIN_RANGE = (0.9, 1.1)  # not measured; from the datasheet accuracy
WRIST_TZ_COUPLING_RANGE = (0.0, 0.1)  # share of the last joint's motor torque left in torque z


def _wrist_obs(component: str, noise: dict, coupling_range: tuple[float, float]) -> ObsTerm:
    return ObsTerm(
        func=v2_mdp.wrist_ft_model,
        params={
            "sensor_cfg": SceneEntityCfg("wrist_ft"),
            "component": component,
            "gain_range": WRIST_GAIN_RANGE,
            "coupling_range": coupling_range,
            **noise,
        },
    )


@configclass
class PomdpObservationsCfg(Sim2RealObservationsCfg):
    """Published observations plus the wrist force/torque reading in the proprioception group."""

    @configclass
    class ProprioCfg(Sim2RealObservationsCfg.ProprioCfg):
        wrist_force = _wrist_obs("force", WRIST_FORCE_NOISE, (0.0, 0.0))
        wrist_torque = _wrist_obs("torque", WRIST_TORQUE_NOISE, WRIST_TZ_COUPLING_RANGE)

    proprio: ProprioCfg = ProprioCfg()


def _make_reset_positioning() -> EventTerm:
    """Published reset families with the hand squared up to the peg and the fingers touching its faces."""
    term = make_task_board_reset_positioning(
        assembly_profile=RECTANGULAR_PEG_16MM_PROFILE,
        assembly_fraction_range=(0.0, 1.5),
        held_geom=RECTANGULAR_PEG_16MM,
        hover_anchor_offset=RECTANGULAR_PEG_16MM_BOARD.assembled_offset,
        grasp_theta_range=(GRASP_START_THETA, GRASP_START_THETA),
    )
    # The published families aim the hand at the peg in world axes, which only fits a wide-open gripper.
    strategies = term.params["reset_term"].params["strategies"]
    # Near the board the hand takes the end keypoint, which keeps the fingers clear of the board.
    chain = strategies["start_assembled"]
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
    # In the air the hand takes any of the keypoints. That step also sets the fingers, to the drawn keypoint's angle.
    hand_on_keypoint = EventTerm(
        func=v2_mdp.reset_ee_pose_on_grasp_keypoint,
        mode="reset",
        params={
            "robot_ik_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
            "held_asset_cfg": SceneEntityCfg("rod"),
            "keypoints": tuple(GRASP_KEYPOINTS.values()),
            "shares": tuple(GRASP_KEYPOINT_SHARES["grasp_asset_in_air"][name] for name in GRASP_KEYPOINTS),
            "gripper_grasp_offset": GRIPPER_GRASP_OFFSET,
            "gripper_coupling": UR7E_GRIPPER_COUPLING,
            "ik_iterations": 25,
            "max_tilt": IN_AIR_MAX_TILT,
        },
    )
    place_peg = strategies["grasp_asset_in_air"][0]
    place_peg = place_peg.replace(params={**place_peg.params, "pose_range": IN_AIR_PEG_RANGE, "symmetry_id": None})
    strategies["grasp_asset_in_air"] = [place_peg, hand_on_keypoint]
    strategies["start_random"] = [
        EventTerm(
            func=v2_mdp.reset_object_pose_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("rod"),
                "support_cfg": SceneEntityCfg("ur5_metal_support"),
                "pose_range": RANDOM_PEG_RANGE,
                "bottom_offset": (0.0, 0.0, 0.0),
                "symmetry_id": None,
            },
        ),
        hand_on_keypoint.replace(
            params={
                **hand_on_keypoint.params,
                "shares": tuple(GRASP_KEYPOINT_SHARES["start_random"][name] for name in GRASP_KEYPOINTS),
                "pose_range": RANDOM_HAND_RANGE,
                "max_tilt": RANDOM_MAX_TILT,
            }
        ),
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
    """Published reset families, all starting with the fingers touching the peg faces."""

    reset_positioning = _make_reset_positioning()
    rand_mass_rod = make_task_board_mass_randomization(PEG_MASS)


@configclass
class NISTRectangularPeg16PomdpEnvCfg(NISTRectangularPeg16RelOSCSim2RealEnvCfg):
    """Published rectangular-peg recipe at full gravity with pre-shaped grasps."""

    events: RectangularPeg16PomdpEventsCfg = RectangularPeg16PomdpEventsCfg()
    observations: PomdpObservationsCfg = PomdpObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # Joint reaction forces of the arm, read by the wrist force/torque observations.
        self.scene.rod.spawn.mass_props.mass = PEG_MASS
        self.scene.wrist_ft = JointWrenchSensorCfg(prim_path="{ENV_REGEX_NS}/Robot", update_period=0.0)
        # No gravity curriculum: the reset event writes full gravity to every world.
        self.curriculum.gravity = None
        self.events.variable_gravity.params["gravity_distribution_params"] = (FULL_GRAVITY, FULL_GRAVITY)
        # Sample reset states whose success rate is near this value most often.
        self.events.reset_positioning.params["sgs_target"] = SGS_TARGET
        # 20 Hz policy. The reward manager multiplies every weight by the policy step, so per-second penalties are
        # unchanged; the two one-off terms (success, failure) are scaled back up to pay what they pay at 10 Hz.
        per_step = self.decimation / CONTROL_DECIMATION
        self.decimation = CONTROL_DECIMATION
        self.episode_length_s = EPISODE_LENGTH_S
        self.sim.render_interval = CONTROL_DECIMATION
        self.rewards.success_reward.weight *= per_step
        self.rewards.fail.weight *= per_step * FAIL_PENALTY_SCALE
