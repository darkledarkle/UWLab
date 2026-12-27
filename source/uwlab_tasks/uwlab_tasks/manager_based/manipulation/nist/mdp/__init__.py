# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for nist."""

from . import vision_degradation  # noqa: F401
from .curriculum import GravityCurriculum  # noqa: F401
from .dino import camera_snapshot_pose, dino_patch_features, vision_config_one_hot  # noqa: F401
from .events import (  # noqa: F401
    grasp_held_asset,
    held_object_in_workspace,
    pickup_start_accepted,
    randomize_arm_from_sysid,
    randomize_rel_cartesian_osc_gains,
    reset_accumulator,
    reset_ee_pose_for_pickup,
    reset_ee_pose_on_grasp_keypoint,
    reset_ee_pose_on_held_grasp,
    reset_ee_pose_uniform,
    reset_held_asset_in_gripper,
    reset_held_asset_in_gripper_on_keypoint,
    reset_held_asset_on_fixed_asset,
    reset_object_pose_uniform,
    reset_strategy_chooser,
    settle_object_under_gravity,
)
from .observations import ScenePointCloud, target_asset_pose_in_root_asset_frame, time_left  # noqa: F401
from .rays import ray_depth_patches  # noqa: F401
from .rewards import (  # noqa: F401
    action_l2_clamped,
    action_rate_l2_clamped,
    is_terminated_term,
    joint_vel_l2_clamped,
    success_reward,
)
from .terminations import abnormal_robot, assembled_success, progress_context, rod_out_of_bound  # noqa: F401
from .warp_colors import randomize_newton_shape_colors  # noqa: F401
from .wrist_ft import wrist_ft_model  # noqa: F401
