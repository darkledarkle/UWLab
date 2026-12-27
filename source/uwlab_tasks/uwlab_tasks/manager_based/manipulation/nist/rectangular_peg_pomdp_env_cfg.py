# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rectangular-peg insertion variant for the partial-observability (POMDP) study."""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import JointWrenchSensorCfg
from isaaclab.utils import configclass
from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from uwlab_assets.robots.ur7e_robotiq_gripper import RateLimitedBinaryJointPositionActionCfg

from . import mdp as v2_mdp
from .assembly_keypoints import RECTANGULAR_PEG_16MM, RECTANGULAR_PEG_16MM_BOARD
from .factory_profiles import RECTANGULAR_PEG_16MM_PROFILE
from .rectangular_peg_env_cfg import NISTRectangularPeg16RelOSCSim2RealEnvCfg, RectangularPeg16EventsCfg
from .rel_osc_env_cfg import Sim2RealObservationsCfg
from .task_board_env_cfg import make_task_board_mass_randomization, make_task_board_reset_positioning

FULL_GRAVITY = (0.0, 0.0, -9.81)  # [m/s^2]
SGS_TARGET = 0.66
# How sharply the sampler prefers cells near the target (see ``beta_sampling_probs``), and how many visits' worth of
# its (family, vision config) group's success rate each cell's estimate starts from.
SGS_KERNEL = {"sgs_kappa": 5.0, "sgs_temperature": 2.0, "sgs_eps": 1e-5, "sgs_prior_visits": 4.0}

# Policy rate. Physics stays at 100 Hz; the policy acts every CONTROL_DECIMATION ticks (the published recipe uses 10).
CONTROL_DECIMATION = 5  # 20 Hz
# Solid stainless steel at the peg's 15.7 x 9.8 x 50 mm; the base task's 0.019 kg is about a third of that.
PEG_MASS = 0.061  # kg, randomized by +-30 percent per environment

EPISODE_LENGTH_S = 14.0  # as AlphaNIST; the published task runs 16 s
# Leaving the workspace with the peg costs this many times the published failure penalty (0.1), so that carrying the
# peg out is never the cheap way to end an episode the policy cannot solve. With exploration noise the action
# penalties of a full episode add up to about 1.5, so the failure has to cost more than that; success pays 10.
FAIL_PENALTY_SCALE = 30.0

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


@configclass
class RectangularPeg16PomdpEventsCfg(RectangularPeg16EventsCfg):
    """The five skill families: the published three with the fingers just short of the peg, and two with it at rest."""

    reset_positioning = make_task_board_reset_positioning(
        assembly_profile=RECTANGULAR_PEG_16MM_PROFILE,
        assembly_fraction_range=(0.0, 1.5),
        held_geom=RECTANGULAR_PEG_16MM,
        hover_anchor_offset=RECTANGULAR_PEG_16MM_BOARD.assembled_offset,
        skill_families=True,
    )
    rand_mass_rod = make_task_board_mass_randomization(PEG_MASS)


@configclass
class NISTRectangularPeg16PomdpEnvCfg(NISTRectangularPeg16RelOSCSim2RealEnvCfg):
    """Published rectangular-peg recipe at full gravity, with reset families for each skill of the task."""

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
            # Families that start with the pads on the part start with the finger target at the close command; every
            # other start keeps the opening the reset left, also next to the close command.
            clamped_margin=0.0,
            clamped_fn=v2_mdp.starts_holding_part,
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
