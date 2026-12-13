# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rectangular-peg insertion variant for the partial-observability (POMDP) study."""

from isaaclab.utils import configclass

from .assembly_keypoints import RECTANGULAR_PEG_16MM, RECTANGULAR_PEG_16MM_BOARD
from .factory_profiles import RECTANGULAR_PEG_16MM_PROFILE
from .rectangular_peg_env_cfg import NISTRectangularPeg16RelOSCSim2RealEnvCfg, RectangularPeg16EventsCfg
from .task_board_env_cfg import make_task_board_reset_positioning

FULL_GRAVITY = (0.0, 0.0, -9.81)  # [m/s^2]
SGS_TARGET = 0.66
# Robotiq driver angle [rad] the fingers open past the calibrated touch angle (larger angle = more closed).
# Estimated as about 0.8 mm of total pad clearance; not yet measured in simulation.
GRASP_CLEARANCE_THETA = 0.008
GRASP_START_THETA = RECTANGULAR_PEG_16MM.grasp_touch_theta_newton - GRASP_CLEARANCE_THETA


@configclass
class RectangularPeg16PomdpEventsCfg(RectangularPeg16EventsCfg):
    """Published reset families, all starting with the fingers just clear of the peg faces."""

    reset_positioning = make_task_board_reset_positioning(
        assembly_profile=RECTANGULAR_PEG_16MM_PROFILE,
        assembly_fraction_range=(0.0, 1.5),
        held_geom=RECTANGULAR_PEG_16MM,
        hover_anchor_offset=RECTANGULAR_PEG_16MM_BOARD.assembled_offset,
        grasp_theta_range=(GRASP_START_THETA, GRASP_START_THETA),
    )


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
