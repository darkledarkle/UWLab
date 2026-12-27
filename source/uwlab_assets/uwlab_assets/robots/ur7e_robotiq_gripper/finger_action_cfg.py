# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable

from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
from isaaclab.utils import configclass

from . import finger_action


@configclass
class RateLimitedBinaryJointPositionActionCfg(BinaryJointPositionActionCfg):
    """Binary joint position action with a speed limit on the position target."""

    class_type: type = finger_action.RateLimitedBinaryJointPositionAction

    speed_limit: float | None = None
    """Fastest the position target moves toward the open or close command [rad/s]. None leaves the target unlimited."""

    speed_limit_scale_range: tuple[float, float] = (1.0, 1.0)
    """Per-environment factor on the speed limit, drawn uniformly at reset."""

    clamped_margin: float = 0.15
    """A joint this close to the close command [rad] at reset starts its target at the close command."""

    clamped_fn: Callable | None = None
    """Called at reset as ``clamped_fn(env, env_ids)`` and returns one bool per environment: True also starts the
    target at the close command, at whatever opening the reset left the joint."""
