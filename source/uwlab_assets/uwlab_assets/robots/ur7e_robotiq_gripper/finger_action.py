# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from . import finger_action_cfg as actions_cfg


class RateLimitedBinaryJointPositionAction(BinaryJointPositionAction):
    """Binary joint position action whose target moves toward the open or close command at a limited speed.

    Each call of :meth:`apply_actions` moves the position target by at most ``speed_limit * scale * physics_dt``,
    where ``scale`` is drawn per environment at reset. Without ``speed_limit`` it is the plain binary action.
    A command that reverses the target first snaps it to the joint, so a clamped grip releases at once and the joint
    then moves at the speed limit. Call it once per physics step (the backend must not handle the decimation itself).

    On reset the target starts where the reset left the joint. A joint within ``clamped_margin`` of the close command
    is taken to be clamped on the held asset and starts at the close command, so its grip force does not fade; so
    does any environment ``clamped_fn`` names, at whatever opening.
    """

    cfg: actions_cfg.RateLimitedBinaryJointPositionActionCfg

    def __init__(self, cfg: actions_cfg.RateLimitedBinaryJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._target = torch.zeros_like(self._processed_actions)
        self._max_step = torch.zeros(self.num_envs, 1, device=self.device)
        if cfg.speed_limit is not None:
            self._joint_ids_t = self._asset.find_joints(cfg.joint_names)[0]
            self._speed = cfg.speed_limit * env.physics_dt

    def apply_actions(self):
        if self.cfg.speed_limit is None:
            return super().apply_actions()
        # A command away from a stalled side (clamped on the peg) starts at the joint: the force drops at once.
        joint_pos = wp.to_torch(self._asset.data.joint_pos)[:, self._joint_ids_t]
        command = self._processed_actions
        self._target.copy_(torch.where(command < self._target, torch.minimum(self._target, joint_pos), self._target))
        self._target.copy_(torch.where(command > self._target, torch.maximum(self._target, joint_pos), self._target))
        step = self._max_step
        self._target += torch.clamp(self._processed_actions - self._target, -step, step)
        self._asset.set_joint_position_target_index(target=self._target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if self.cfg.speed_limit is None:
            return
        if env_ids is None:
            env_ids = slice(None)
        joint_pos = wp.to_torch(self._asset.data.joint_pos)[env_ids][:, self._joint_ids_t]
        clamped = (joint_pos - self._close_command).abs() <= self.cfg.clamped_margin
        if self.cfg.clamped_fn is not None:
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
            clamped = clamped | self.cfg.clamped_fn(self._env, ids).view(-1, 1)
        self._target[env_ids] = torch.where(clamped, self._close_command.expand_as(joint_pos), joint_pos)
        low, high = self.cfg.speed_limit_scale_range
        scale = torch.empty_like(joint_pos[:, :1]).uniform_(low, high)
        self._max_step[env_ids] = self._speed * scale
