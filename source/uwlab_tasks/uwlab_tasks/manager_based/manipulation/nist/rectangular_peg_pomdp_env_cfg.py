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
from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from uwlab_assets.robots.ur7e_robotiq_gripper import RateLimitedBinaryJointPositionActionCfg

from . import mdp as v2_mdp
from .assembly_keypoints import (
    RECTANGULAR_PEG_16MM,
    RECTANGULAR_PEG_16MM_BOARD,
    RECTANGULAR_PEG_16MM_NARROW_FACE_GRASP,
    RECTANGULAR_PEG_16MM_NARROW_FACE_TOUCH_THETA,
)
from .env_cfg import (
    _UR7E_ARM_JOINTS,
    _UR7E_EE_BODY,
    GRIPPER_GRASP_OFFSET,
    NIST_BOARD_SIM2REAL_RANGE,
    ROD_AIR_RANGE,
    UR7E_GRIPPER_COUPLING,
)
from .factory_profiles import RECTANGULAR_PEG_16MM_PROFILE
from .rectangular_peg_env_cfg import NISTRectangularPeg16RelOSCSim2RealEnvCfg, RectangularPeg16EventsCfg
from .rel_osc_env_cfg import Sim2RealObservationsCfg
from .task_board_env_cfg import make_task_board_reset_positioning

FULL_GRAVITY = (0.0, 0.0, -9.81)  # [m/s^2]
SGS_TARGET = 0.66
# How sharply the sampler prefers cells near the target (see ``beta_sampling_probs``), and how many visits' worth of
# its (family, vision config) group's success rate each cell's estimate starts from.
SGS_KERNEL = {"sgs_kappa": 5.0, "sgs_temperature": 2.0, "sgs_eps": 1e-5, "sgs_prior_visits": 4.0}

# Policy rate. Physics stays at 100 Hz; the policy acts every CONTROL_DECIMATION ticks (the published recipe uses 10).
CONTROL_DECIMATION = 5  # 20 Hz
# Solid stainless steel at the peg's 15.7 x 9.8 x 50 mm; the base task's 0.019 kg is about a third of that.
PEG_MASS = 0.061  # kg, randomized by +-30 percent per environment
from .task_board_env_cfg import make_task_board_mass_randomization

EPISODE_LENGTH_S = 14.0  # as AlphaNIST; the published task runs 16 s
# Robotiq driver angle [rad] the closed-start families begin at: the calibrated angle where the pads touch the peg.
GRASP_START_THETA = RECTANGULAR_PEG_16MM.grasp_touch_theta_newton

# Ways the pads hold the peg near its top end: grasp frame on the peg, driver angle [rad] that touches there.
GRASP_KEYPOINTS = {
    "wide_faces": (RECTANGULAR_PEG_16MM.grasp_offset, GRASP_START_THETA),
    "narrow_faces": (RECTANGULAR_PEG_16MM_NARROW_FACE_GRASP, RECTANGULAR_PEG_16MM_NARROW_FACE_TOUCH_THETA),
}
# Share of each keypoint among the banked states of the families that draw one; the others use "wide_faces".
GRASP_KEYPOINT_SHARES = {
    "start_assembled": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
    "start_grasped": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
    "start_in_air": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
    # Pinching a lying peg from the top: on a wide face it is held by its narrow faces and the other way round.
    "start_pickup": {"wide_faces": 1 / 2, "narrow_faces": 1 / 2},
}

# Closer starts. The board's centre is drawn in a 10 x 20 cm box [m] in the robot-base frame (the published box is
# 25 x 40 cm); the yaw range is the published one.
BOARD_RANGE = {**NIST_BOARD_SIM2REAL_RANGE, "x": (0.375, 0.475), "y": (0.0, 0.20)}
# The hole on the board, in the board's frame: start_in_air and start_pickup place the peg around it.
HOLE_OFFSET = RECTANGULAR_PEG_16MM_BOARD.assembled_offset
# Those two families draw the peg within this far [m] of the hole, in x and in y along the world axes.
START_NEAR_HOLE = 0.10

# The in-air family, start_in_air. The hand leans up to this far from pointing straight down [rad].
MAX_HAND_TILT = math.radians(30.0)
# The hand pivots up to this far off the peg's long axis [rad], to either side, in the plane of the pads: 0 is in
# line with the peg and 90 degrees is the pickup grip. The peg's lean follows: the hand's lean minus the pivot.
MAX_GRASP_ANGLE = math.radians(90.0)
# Side of the hand that faces up, along the hand's grasp x axis: the wrist camera's side (measured at -69 mm on x).
HAND_TOP_SIDE = -1.0
# Shift of the hand off the grasp point [m], along the pad width (x) and along the hand (z).
HAND_SHIFT_RANGE = {"x": (-0.005, 0.005), "z": (-0.005, 0.005)}
# Where the peg's tip goes: x and y are offsets from the hole of that environment's board, z is the height over the
# support plate. The keypoint step sets its orientation. One family covers what were two: the published in-air
# heights (0.10-0.30 m) and the low starts (0.015-0.15 m).
IN_AIR_PEG_RANGE = {
    "x": (-START_NEAR_HOLE, START_NEAR_HOLE),
    "y": (-START_NEAR_HOLE, START_NEAR_HOLE),
    "z": (0.015, ROD_AIR_RANGE["z"][1]),
}

# Leaving the workspace with the peg costs this many times the published failure penalty (0.1), so that carrying the
# peg out is never the cheap way to end an episode the policy cannot solve. With exploration noise the action
# penalties of a full episode add up to about 1.5, so the failure has to cost more than that; success pays 10.
FAIL_PENALTY_SCALE = 30.0

# start_pickup: the peg is dropped near the hole (x and y are offsets from it) and left where it comes to rest, on the
# board or the table.
PICKUP_UPRIGHT_FRACTION = 0.0  # every pickup start leaves the peg lying where it came to rest
PICKUP_DROP_RANGE = {
    "x": (-START_NEAR_HOLE, START_NEAR_HOLE),
    "y": (-START_NEAR_HOLE, START_NEAR_HOLE),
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
# A lying peg is pinched from the top. Peg axis whose face is down (x: 16 mm width, y: 10 mm thickness) -> keypoint
# index in GRASP_KEYPOINTS: resting on a narrow face (x vertical) it is held by its wide faces, and the reverse.
PICKUP_KEYPOINT_FOR_DOWN_AXIS = (0, 1)
PICKUP_MAX_HEIGHT = 0.11  # [m] the hand starts up to this far above the grasp pose (the old hover reached 0.113)
# The fingertips hang this far below the hand's grasp point (measured: they sink 1.2 mm into the table with a peg on a
# narrow face, whose grasp point is 8 mm up, and 4.1 mm with a peg on a wide face, 5 mm up), so the lowest hand rests
# that much above the grasp frame, plus a margin. Half-thickness [m] of the peg along its x and y axes.
PICKUP_FINGERTIP_DEPTH = 0.0092
PICKUP_FINGERTIP_MARGIN = 0.0005
PICKUP_PEG_HALF_SIZE = (PEG_BOX[1][0], PEG_BOX[1][1])
PICKUP_GRASP_FRACTION = 0.50  # share of the candidates with the hand already down at the grasp, fingers at any opening
PICKUP_MAX_FLAT_TILT = math.radians(10.0)  # a peg tilted more than this off lying on a face is rejected
# Accepted when, after this long with the arm and fingers pinned, the peg moved less than the first two limits and the
# hand is within the last two of the commanded pose.
PICKUP_HOLD_TIME_S = 0.2
PICKUP_MAX_PEG_SHIFT = 0.001  # [m]
PICKUP_MAX_PEG_TURN = math.radians(2.0)
PICKUP_MAX_HAND_ERROR = 0.003  # [m]
PICKUP_MAX_HAND_TURN = math.radians(3.0)

# Wrist force/torque sensor model, fitted to recordings of the real UR7e flange sensor (2026-11-02).
WRIST_FORCE_NOISE = {"white_std": 0.05, "bias_std": 0.2, "drift_std": 0.01, "clip": (-50.0, 50.0)}  # [N], [N/s]
WRIST_TORQUE_NOISE = {"white_std": 0.002, "bias_std": 0.02, "drift_std": 0.002, "clip": (-10.0, 10.0)}  # [N m]
WRIST_GAIN_RANGE = (0.9, 1.1)  # not measured; from the datasheet accuracy
WRIST_TZ_COUPLING_RANGE = (0.0, 0.1)  # share of the last joint's motor torque left in torque z

# Tracking-error limit of the real torque controller (position [m], rotation [rad]).
POSE_ERROR_CLIP = (0.05, 0.3)

# Finger joint stiffness [N m/rad], nominal; the reset-time gain randomisation scales it by 0.5-2x (log-uniform).
# Measured at touch: about 60 N clamp per pad (the base 17 gave about 16 N and let the peg swing in the pads).
FINGER_STIFFNESS = 68.0
# Finger speed [rad/s] and its per-reset scale: the real Robotiq 2F-85 finger, as the old OmniReset preset modelled it.
FINGER_SPEED_LIMIT = 0.77
FINGER_SPEED_SCALE_RANGE = (0.9, 1.1)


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
    # Near the board the hand takes a keypoint at the peg's end, which keeps the fingers clear of the board. That step
    # also sets the fingers, to the drawn keypoint's angle.
    chain = strategies["start_assembled"]
    index = next(i for i, step in enumerate(chain) if step.func is v2_mdp.reset_ee_pose_uniform)
    chain[index : index + 2] = [
        EventTerm(
            func=v2_mdp.reset_ee_pose_on_grasp_keypoint,
            mode="reset",
            params={
                "robot_ik_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
                "held_asset_cfg": SceneEntityCfg("rod"),
                "keypoints": tuple(GRASP_KEYPOINTS.values()),
                "shares": tuple(GRASP_KEYPOINT_SHARES["start_assembled"][name] for name in GRASP_KEYPOINTS),
                "gripper_grasp_offset": GRIPPER_GRASP_OFFSET,
                "gripper_coupling": UR7E_GRIPPER_COUPLING,
                "ik_iterations": 25,
            },
        )
    ]
    # In start_grasped the hand hovers first and the peg is then placed in it, on the drawn keypoint.
    chain = strategies["start_grasped"]
    index = next(i for i, step in enumerate(chain) if step.func is v2_mdp.reset_held_asset_in_gripper)
    place = chain[index].params
    chain[index:] = [
        EventTerm(
            func=v2_mdp.reset_held_asset_in_gripper_on_keypoint,
            mode="reset",
            params={
                "robot_ik_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
                "holding_body_cfg": place["holding_body_cfg"],
                "held_asset_cfg": place["held_asset_cfg"],
                "keypoints": tuple(GRASP_KEYPOINTS.values()),
                "shares": tuple(GRASP_KEYPOINT_SHARES["start_grasped"][name] for name in GRASP_KEYPOINTS),
                "gripper_grasp_offset": place["gripper_grasp_offset"],
                "gripper_coupling": UR7E_GRIPPER_COUPLING,
                "held_asset_inhand_range": place["held_asset_inhand_range"],
                "symmetry_id": place["symmetry_id"],
            },
        )
    ]
    # In the air the hand takes any of the keypoints. That step also sets the fingers, to the drawn keypoint's angle.
    hand_on_keypoint = EventTerm(
        func=v2_mdp.reset_ee_pose_on_grasp_keypoint,
        mode="reset",
        params={
            "robot_ik_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY),
            "held_asset_cfg": SceneEntityCfg("rod"),
            "keypoints": tuple(GRASP_KEYPOINTS.values()),
            "shares": tuple(GRASP_KEYPOINT_SHARES["start_in_air"][name] for name in GRASP_KEYPOINTS),
            "gripper_grasp_offset": GRIPPER_GRASP_OFFSET,
            "gripper_coupling": UR7E_GRIPPER_COUPLING,
            "pose_range": HAND_SHIFT_RANGE,
            "ik_iterations": 25,
            "max_hand_tilt": MAX_HAND_TILT,
            "max_grasp_angle": MAX_GRASP_ANGLE,
            "top_side": HAND_TOP_SIDE,
        },
    )
    # The published in-air family is replaced by start_in_air.
    del strategies["grasp_asset_in_air"]
    strategies["start_in_air"] = [
        EventTerm(
            func=v2_mdp.reset_object_pose_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("rod"),
                "support_cfg": SceneEntityCfg("ur5_metal_support"),
                "pose_range": IN_AIR_PEG_RANGE,
                "bottom_offset": (0.0, 0.0, 0.0),
                "symmetry_id": None,
                "xy_anchor_cfg": SceneEntityCfg("nistboard"),
                "xy_anchor_offset": HOLE_OFFSET,
            },
        ),
        hand_on_keypoint,
    ]
    arm_ik = SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY)
    # Rejects a peg that did not come to rest (the settle step parks it high above the scene).
    term.params["acceptance_conditions"]["held_object_in_workspace"] = v2_mdp.held_object_in_workspace
    term.params["acceptance_conditions"]["pickup_start_accepted"] = v2_mdp.pickup_start_accepted
    strategies["start_pickup"] = [
        EventTerm(
            func=v2_mdp.reset_object_pose_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("rod"),
                "support_cfg": SceneEntityCfg("ur5_metal_support"),
                "pose_range": PICKUP_DROP_RANGE,
                "xy_anchor_cfg": SceneEntityCfg("nistboard"),
                "xy_anchor_offset": HOLE_OFFSET,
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
                "held_asset_cfg": SceneEntityCfg("rod"),
                "keypoints": tuple(GRASP_KEYPOINTS.values()),
                "shares": tuple(GRASP_KEYPOINT_SHARES["start_pickup"][name] for name in GRASP_KEYPOINTS),
                "gripper_grasp_offset": GRIPPER_GRASP_OFFSET,
                "gripper_coupling": UR7E_GRIPPER_COUPLING,
                "reset_assets": tuple(term.params["reset_assets"]),
                "keypoint_for_down_axis": PICKUP_KEYPOINT_FOR_DOWN_AXIS,
                "max_height": PICKUP_MAX_HEIGHT,
                "fingertip_depth": PICKUP_FINGERTIP_DEPTH,
                "fingertip_margin": PICKUP_FINGERTIP_MARGIN,
                "rest_half_size": PICKUP_PEG_HALF_SIZE,
                "grasp_fraction": PICKUP_GRASP_FRACTION,
                "max_flat_tilt": PICKUP_MAX_FLAT_TILT,
                "settle_time_s": PICKUP_HOLD_TIME_S,
                "max_peg_shift": PICKUP_MAX_PEG_SHIFT,
                "max_peg_turn": PICKUP_MAX_PEG_TURN,
                "max_hand_error": PICKUP_MAX_HAND_ERROR,
                "max_hand_turn": PICKUP_MAX_HAND_TURN,
                "ik_iterations": 25,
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

    # Integrate the compensated flange wrench before applying policy-rate noise and tare.
    average_wrist_wrench: bool = False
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
        self.events.reset_positioning.params.update(SGS_KERNEL)
        # Closer starts: a smaller box for the board's centre.
        self.events.reset_board.params["pose_range"] = BOARD_RANGE
        # 20 Hz policy. The reward manager multiplies every weight by the policy step, so per-second penalties are
        # unchanged; the two one-off terms (success, failure) are scaled back up to pay what they pay at 10 Hz.
        per_step = self.decimation / CONTROL_DECIMATION
        self.decimation = CONTROL_DECIMATION
        self.episode_length_s = EPISODE_LENGTH_S
        self.sim.render_interval = CONTROL_DECIMATION
        self.rewards.success_reward.weight *= per_step
        self.rewards.fail.weight *= per_step * FAIL_PENALTY_SCALE
        self.actions.arm.pose_error_clip = POSE_ERROR_CLIP
        gripper = self.actions.gripper
        self.actions.gripper = RateLimitedBinaryJointPositionActionCfg(
            asset_name=gripper.asset_name,
            joint_names=gripper.joint_names,
            open_command_expr=gripper.open_command_expr,
            close_command_expr=gripper.close_command_expr,
            speed_limit=FINGER_SPEED_LIMIT,
            speed_limit_scale_range=FINGER_SPEED_SCALE_RANGE,
        )
        # Contact dimension 4 (torsional friction) on the robot's colliders, so the flat pads resist the peg twisting about
        # the pad-to-pad line. The config layer applies it per asset, not per shape; a pad-peg contact takes the larger.
        props = self.scene.robot.spawn.collision_props
        self.scene.robot.spawn.collision_props = [
            *(props if isinstance(props, (list, tuple)) else [] if props is None else [props]),
            MujocoCollisionCfg(condim=4),
        ]
        self.scene.robot = self.scene.robot.replace(
            actuators={
                **self.scene.robot.actuators,
                "gripper": self.scene.robot.actuators["gripper"].replace(stiffness=FINGER_STIFFNESS),
            }
        )
