# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events for nist."""

from __future__ import annotations

import functools
import json
import math
import os
import torch
import yaml
from pathlib import Path
from tqdm import tqdm
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import warp as wp
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.assets import retrieve_file_path

from ...assembly_symmetry import apply, sample_pose
from ..utils.collision_analyzer_cfg import CollisionAnalyzerCfg
from ..utils.cell_success import SGS_ESTIMATORS, CellSuccessCounts, PrequentialScore
from ..utils.state_buffer import StateBuffer
from ..utils.state_ops import get_reset_state, reset_state_dim, set_reset_state
from .vision_degradation import CONFIGS

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    from ..assembly_keypoints import Offset
    from ..utils import AssemblyProfileCfg

_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def invalid_asset_pair_root_pose_mask(
    first_root_pos: torch.Tensor,
    second_root_pos: torch.Tensor,
    min_separation: float,
) -> torch.Tensor:
    """Flag non-finite or implausibly co-located asset-root positions."""
    if first_root_pos.shape != second_root_pos.shape or first_root_pos.ndim != 2 or first_root_pos.shape[-1] != 3:
        raise ValueError(
            "asset root positions must both have shape [num_envs, 3], got "
            f"{tuple(first_root_pos.shape)} and {tuple(second_root_pos.shape)}."
        )
    if min_separation <= 0.0:
        raise ValueError(f"min_separation must be positive, got {min_separation}.")
    finite = torch.isfinite(first_root_pos).all(dim=-1) & torch.isfinite(second_root_pos).all(dim=-1)
    separation = torch.linalg.vector_norm(first_root_pos - second_root_pos, dim=-1)
    return ~finite | (separation < min_separation)


def validate_asset_pair_reset_readback(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_pair: tuple[str, str],
    min_separation: float,
) -> None:
    """Fail fast when a reset reads back non-finite or co-located asset roots."""
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    first_name, second_name = asset_pair
    first_pos = wp.to_torch(env.scene[first_name].data.root_pos_w)[env_ids]
    second_pos = wp.to_torch(env.scene[second_name].data.root_pos_w)[env_ids]
    invalid = invalid_asset_pair_root_pose_mask(first_pos, second_pos, min_separation)
    if not invalid.any():
        return

    invalid_ids = env_ids[invalid]
    separation = torch.linalg.vector_norm(first_pos - second_pos, dim=-1)
    sample_ids = invalid_ids[:8].detach().cpu().tolist()
    sample_separation = separation[invalid][:8].detach().cpu().tolist()
    raise RuntimeError(
        "reset readback validation failed for asset pair "
        f"{asset_pair}: {invalid_ids.numel()}/{env_ids.numel()} environments have non-finite roots or root "
        f"separation < {min_separation} m; sample env_ids={sample_ids}, separations={sample_separation}."
    )


def reset_object_pose_uniform(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    support_cfg: SceneEntityCfg,
    pose_range: dict[str, tuple[float, float]],
    bottom_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    symmetry_id: str | None = None,
    xy_anchor_cfg: SceneEntityCfg | None = None,
    xy_anchor_offset: Offset | None = None,
) -> None:
    """Sample a world-axis pose relative to the support position.

    Subtract bottom_offset to place the object flush on the support; use xyzw quaternions.
    With xy_anchor_cfg the x and y samples are world-axis offsets from that asset's root, or from xy_anchor_offset
    on it, at its current pose; the height stays relative to the support.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    asset = env.scene[asset_cfg.name]
    support = env.scene[support_cfg.name]

    ranges = torch.tensor([pose_range.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=env.device)
    samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=env.device)

    support_pos = wp.to_torch(support.data.root_pos_w)[env_ids]
    bottom = torch.tensor(bottom_offset, device=env.device)
    positions = support_pos + samples[:, 0:3] - bottom
    if xy_anchor_cfg is not None:
        anchor = env.scene[xy_anchor_cfg.name]
        if xy_anchor_offset is not None:
            anchor_pos = xy_anchor_offset.apply(anchor)[0][env_ids]
        else:
            anchor_pos = wp.to_torch(anchor.data.root_pos_w)[env_ids]
        positions[:, 0:2] = anchor_pos[:, 0:2] + samples[:, 0:2] - bottom[0:2]
    orientations = math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])
    if symmetry_id is not None:
        positions, orientations = sample_pose(positions, orientations, symmetry_id)

    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


_PROFILE_CACHE: dict[int, object] = {}


def reset_held_asset_on_fixed_asset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    assembly_profile: AssemblyProfileCfg,
    held_asset_align_offset: Offset,
    assembly_fraction_range: tuple[float, float],
    fixed_asset_cfg: SceneEntityCfg,
    held_asset_cfg: SceneEntityCfg,
    symmetry_id: str | None = None,
) -> None:
    """Place the held object along its assembly profile after resetting the fixed asset.

    Fractions sample uniformly from assembly_fraction_range; zero is fully assembled.
    Compose the sampled mating pose onto the fixed root, then subtract the held
    alignment offset. Sample an equivalent pose under the held asset's symmetry group.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    profile = _PROFILE_CACHE.get(id(assembly_profile))
    if profile is None:
        profile = assembly_profile.class_type(assembly_profile)
        _PROFILE_CACHE[id(assembly_profile)] = profile

    fixed_asset = env.scene[fixed_asset_cfg.name]
    held_asset = env.scene[held_asset_cfg.name]

    pos_offset, quat_offset = profile.sample(assembly_fraction_range, len(env_ids), env.device)
    fixed_pos = wp.to_torch(fixed_asset.data.root_pos_w)[env_ids]
    fixed_quat = wp.to_torch(fixed_asset.data.root_quat_w)[env_ids]
    pos, quat = math_utils.combine_frame_transforms(fixed_pos, fixed_quat, pos_offset, quat_offset)
    pose = torch.cat(held_asset_align_offset.subtract(pos, quat), dim=1)

    if symmetry_id is not None:
        pos, quat = sample_pose(pose[:, :3], pose[:, 3:7], symmetry_id)
        pose = torch.cat((pos, quat), dim=-1)

    held_asset.write_root_pose_to_sim(pose, env_ids=env_ids)
    held_asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


class reset_ee_pose_uniform(ManagerTermBase):
    """Use damped-least-squares IK to reach a sampled end-effector pose.

    Position is a world-axis offset from the robot base or optional anchor frame.
    Orientation is world-frame roll/pitch/yaw; robot_ik_cfg selects joints and body.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        robot_ik_cfg: SceneEntityCfg = cfg.params["robot_ik_cfg"]
        pose_range: dict[str, tuple[float, float]] = cfg.params["pose_range"]
        anchor_cfg: SceneEntityCfg | None = cfg.params.get("anchor_cfg")

        self.ranges = torch.tensor([pose_range.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=env.device)
        self.robot: Articulation = env.scene[robot_ik_cfg.name]
        self.joint_ids = robot_ik_cfg.joint_ids
        # Anchor for the target position (None -> robot base).
        self.anchor_asset = env.scene[anchor_cfg.name] if anchor_cfg is not None else None
        self.anchor_offset: Offset | None = cfg.params.get("anchor_offset")

        self._solver_cfg = DifferentialInverseKinematicsActionCfg(
            asset_name=robot_ik_cfg.name,
            joint_names=robot_ik_cfg.joint_names,  # type: ignore
            body_name=robot_ik_cfg.body_names,  # type: ignore
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            scale=1.0,
        )
        self.solver: DifferentialInverseKinematicsAction | None = None
        # How far each environment's latest solve ended from its target: position [m] and rotation [rad].
        self.ik_pos_error = torch.zeros(env.num_envs, device=env.device)
        self.ik_rot_error = torch.zeros(env.num_envs, device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        robot_ik_cfg: SceneEntityCfg,
        pose_range: dict[str, tuple[float, float]],
        anchor_cfg: SceneEntityCfg | None = None,
        anchor_offset: Offset | None = None,
        ik_iterations: int = 10,
    ) -> None:
        env_ids = self._seed_arm(env, env_ids)
        samples = math_utils.sample_uniform(self.ranges[:, 0], self.ranges[:, 1], (len(env_ids), 6), device=env.device)
        # Position anchor: robot base, or another asset's offset (e.g. rod grasp point).
        if self.anchor_asset is None:
            anchor_pos = wp.to_torch(self.robot.data.root_link_pos_w)[env_ids]
        elif self.anchor_offset is not None:
            anchor_pos = self.anchor_offset.apply(self.anchor_asset)[0][env_ids]
        else:
            anchor_pos = wp.to_torch(self.anchor_asset.data.root_pos_w)[env_ids]
        pos_w = anchor_pos + samples[:, 0:3]
        quat_w = math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])
        self._solve_ik(env_ids, pos_w, quat_w, ik_iterations)

    def _seed_arm(self, env: ManagerBasedEnv, env_ids: torch.Tensor | slice) -> torch.Tensor:
        """Put the arm at its nominal joints and return the environment ids as a tensor."""
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if self.solver is None:
            self.solver = self._solver_cfg.class_type(self._solver_cfg, env)

        # Seed every candidate independently; collection retries must not inherit the previous IK solution.
        nominal = wp.to_torch(self.robot.data.default_joint_pos)[env_ids][:, self.joint_ids]
        self.robot.write_joint_position_to_sim(position=nominal, joint_ids=self.joint_ids, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(
            velocity=torch.zeros_like(nominal), joint_ids=self.joint_ids, env_ids=env_ids
        )
        return env_ids

    def _solve_ik(self, env_ids: torch.Tensor, pos_w: torch.Tensor, quat_w: torch.Tensor, ik_iterations: int) -> None:
        """Iterate the arm joints toward a world-frame end-effector pose."""
        # Robot base frame -- used to convert the world target into base frame for IK.
        root_pos = wp.to_torch(self.robot.data.root_link_pos_w)[env_ids]
        root_quat = wp.to_torch(self.robot.data.root_link_quat_w)[env_ids]
        pos_b, quat_b = self.solver._compute_frame_pose()
        pos_b[env_ids], quat_b[env_ids] = math_utils.subtract_frame_transforms(root_pos, root_quat, pos_w, quat_w)
        self.solver.process_actions(torch.cat([pos_b, quat_b], dim=1))

        limits = wp.to_torch(self.robot.data.joint_pos_limits)[env_ids][:, self.joint_ids]
        for _ in range(ik_iterations):
            self.solver.apply_actions()
            joint_pos = wp.to_torch(self.robot.data.joint_pos)[env_ids]
            joint_pos_target = wp.to_torch(self.robot.data.joint_pos_target)[env_ids]
            delta_joint_pos = 0.25 * (joint_pos_target - joint_pos)
            self.robot.write_joint_position_to_sim(
                position=torch.clamp((delta_joint_pos + joint_pos)[:, self.joint_ids], limits[..., 0], limits[..., 1]),
                joint_ids=self.joint_ids,
                env_ids=env_ids,  # type: ignore
            )
        # Refresh the jacobian view for the next solve.
        self.solver._compute_frame_jacobian()
        reached_pos, reached_quat = self.solver._compute_frame_pose()
        self.ik_pos_error[env_ids] = (reached_pos[env_ids] - pos_b[env_ids]).norm(dim=1)
        self.ik_rot_error[env_ids] = math_utils.quat_error_magnitude(reached_quat[env_ids], quat_b[env_ids])


class reset_ee_pose_on_held_grasp(reset_ee_pose_uniform):
    """Use IK to put the end effector on the held asset's grasp frame, squared up to its faces.

    The inverse of :func:`reset_held_asset_in_gripper`: the asset stays where it is and the hand moves to it.
    pose_range optionally jitters the target in the grasp frame.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        if cfg.params.get("pose_range") is None:  # the manager fills unset arguments with their None default
            cfg.params["pose_range"] = {}
        super().__init__(cfg, env)
        self.held = env.scene[cfg.params["held_asset_cfg"].name]

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        robot_ik_cfg: SceneEntityCfg,
        held_asset_cfg: SceneEntityCfg,
        held_asset_graspable_offset: Offset,
        gripper_grasp_offset: Offset,
        pose_range: dict[str, tuple[float, float]] | None = None,
        ik_iterations: int = 10,
    ) -> None:
        env_ids = self._seed_arm(env, env_ids)
        n = len(env_ids)
        grasp_pos, grasp_quat = held_asset_graspable_offset.apply(self.held)
        grasp_pos, grasp_quat = grasp_pos[env_ids], grasp_quat[env_ids]
        samples = math_utils.sample_uniform(self.ranges[:, 0], self.ranges[:, 1], (n, 6), device=env.device)
        pos_w = grasp_pos + math_utils.quat_apply(grasp_quat, samples[:, 0:3])
        grasp_quat = math_utils.quat_mul(
            grasp_quat, math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])
        )
        hand_to_grasp = gripper_grasp_offset.quat_t(env.device).expand(n, -1)
        quat_w = math_utils.quat_mul(grasp_quat, math_utils.quat_inv(hand_to_grasp))
        self._solve_ik(env_ids, pos_w, quat_w, ik_iterations)


def held_object_in_workspace(env: ManagerBasedEnv, env_ids: torch.Tensor, max_height: float = 1.0) -> torch.Tensor:
    """Acceptance check: the held object has a finite pose below ``max_height`` [m] over its environment origin.

    :class:`settle_object_under_gravity` parks an object that did not come to rest above this height.
    """
    pose = wp.to_torch(env.scene["rod"].data.root_state_w)[env_ids, :7]
    return torch.isfinite(pose).all(dim=1) & (pose[:, 2] - env.scene.env_origins[env_ids, 2] < max_height)


def underside_overhang(
    points: torch.Tensor, contact: torch.Tensor, contact_tol: float, directions: torch.Tensor
) -> torch.Tensor:
    """``(n,)`` how far [m] an object's underside sticks out past its points of contact, in the worst horizontal
    direction.

    ``points`` (n, m, 3) lie on the object's surface, ``contact`` (n, m) marks those touching what it lies on, and
    ``directions`` (d, 2) are horizontal unit vectors. The underside is every point within ``contact_tol`` of the
    lowest. Zero when the underside is in contact out to its ends, infinite when none of it is in contact.
    """
    underside = points[:, :, 2] < points[:, :, 2].amin(dim=1, keepdim=True) + contact_tol
    reach = points[:, :, :2] @ directions.T  # (n, m, d): how far out each point is
    out = torch.where(underside[:, :, None], reach, -torch.inf).amax(dim=1)
    held = torch.where((underside & contact)[:, :, None], reach, -torch.inf).amax(dim=1)
    return (out - held).amax(dim=1).clamp_min(0.0)


class settle_object_under_gravity(ManagerTermBase):
    """Let a freshly placed object fall into the scene, keep where it came to rest, and restore everything else.

    Stepping advances every environment, and the others may hold unfinished or rejected candidates that the solver
    cannot step, so all of them run a copy of one of the drops with the arm held at ``park_joint_pos``. Afterwards
    every body returns to the state it had before, except the object in the requested environments, which takes its
    resting pose.

    The object is at rest when, window after window of ``rest_window_s``, it moved less than ``rest_shift`` [m] and
    turned less than ``rest_turn`` [rad], ``rest_windows`` times running (the solver's velocity is no measure: it
    reports a steady spin for a part lying still on a mesh). The drop runs until every object is at rest, at most
    ``settle_time_s``.

    With ``surface_names`` the object must also lie on exactly one of those assets, by the signed distance of points
    on its collision surface to each: within ``contact_tol`` [m] of one and of no other (not propped between the
    board and the table), not touching the parked robot, and with its underside, the points within ``contact_tol`` of
    its lowest, sticking out past the points in contact by at most ``max_overhang`` [m] in any horizontal direction
    (not hanging over an edge). Nothing here depends on the object's shape.

    With ``object_box`` a share of the rested objects is stood up on its tip at the place it came to rest. An object
    that did not come to rest is parked ``PARK_HEIGHT`` above the scene for :func:`held_object_in_workspace` to reject.
    Meant for reset-bank collection, where no episode is running.
    """

    PARK_HEIGHT = 3.0  # [m]
    OVERHANG_DIRECTIONS = 24

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        self.support = env.scene[cfg.params["support_cfg"].name]
        self.robot: Articulation = env.scene[cfg.params["robot_cfg"].name]
        robot_cfg: SceneEntityCfg = cfg.params["robot_cfg"]
        self.hold = wp.to_torch(self.robot.data.default_joint_pos).clone()
        self.hold[:, robot_cfg.joint_ids] = torch.tensor(cfg.params["park_joint_pos"], device=env.device)
        # Corners of the object's bounding box in its own frame, for finding its lowest point when standing it up.
        self.corners = None
        if cfg.params.get("object_box") is not None:
            lo, hi = (torch.tensor(v, device=env.device) for v in cfg.params["object_box"])
            picks = torch.cartesian_prod(*[torch.tensor([0, 1], device=env.device)] * 3)
            self.corners = torch.where(picks.bool(), hi, lo)  # (8, 3)
        elif cfg.params.get("upright_fraction", 0.0) > 0.0:
            raise ValueError("upright_fraction needs object_box")
        # Signed distance from points on the object to each surface it may lie on, and to the robot.
        from isaaclab.managers import SceneEntityCfg

        self.surface_names = tuple(cfg.params.get("surface_names") or ())
        self.distance_to = {}
        for name in (*self.surface_names, robot_cfg.name) if self.surface_names else ():
            analyzer_cfg = CollisionAnalyzerCfg(
                num_points=int(cfg.params.get("surface_points") or 512),
                max_dist=0.5,
                min_dist=-1.0,  # non-zero: signed distances
                asset_cfg=SceneEntityCfg(cfg.params["asset_cfg"].name),
                obstacle_cfgs=[SceneEntityCfg(name)],
            )
            self.distance_to[name] = analyzer_cfg.class_type(analyzer_cfg, env)
        angles = torch.arange(self.OVERHANG_DIRECTIONS, device=env.device) * (2 * math.pi / self.OVERHANG_DIRECTIONS)
        self.directions = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
        self.calls = 0
        self.rested_total = 0
        self.dropped_total = 0
        self.failed: dict[str, int] = {}  # drops that failed each resting check

    def resting_contact(
        self, env: ManagerBasedEnv, env_ids: torch.Tensor, contact_tol: float = 0.001
    ) -> dict[str, torch.Tensor]:
        """What the object touches in its current pose: ``clearance`` (n, surfaces) [m] to each surface, ``touched``
        (n, surfaces) bool, ``robot_clearance`` (n,) [m] and ``overhang`` (n,) [m], how far its underside sticks out
        past its points of contact with the first surface it touches (infinite when it touches none)."""
        n = len(env_ids)
        robot_name = self.cfg.params["robot_cfg"].name
        pose = wp.to_torch(self.asset.data.root_state_w)[env_ids, :7]
        touched, clearance, overhang = [], [], torch.full((n,), float("inf"), device=env.device)
        for name in self.surface_names:
            analyzer = self.distance_to[name]
            analyzer(env, env_ids)
            m = analyzer.cfg.num_points
            distance = wp.to_torch(analyzer.wp_signs)[: n * m].view(n, m)
            contact = distance < contact_tol
            touched.append(contact.any(dim=1))
            clearance.append(distance.amin(dim=1).clone())
            local = analyzer.local_pts[env_ids][:, 0]
            points = pose[:, None, :3] + math_utils.quat_apply(
                pose[:, None, 3:7].expand(n, m, 4).reshape(-1, 4), local.reshape(-1, 3)
            ).view(n, m, 3)
            first = touched[-1] & torch.isinf(overhang)
            overhang = torch.where(first, underside_overhang(points, contact, contact_tol, self.directions), overhang)
        analyzer = self.distance_to[robot_name]
        analyzer(env, env_ids)
        robot_points = wp.to_torch(analyzer.wp_signs)[: n * analyzer.cfg.num_points].view(n, -1)
        robot_clearance = robot_points.amin(dim=1).clone()
        return {
            "clearance": torch.stack(clearance, dim=1),
            "touched": torch.stack(touched, dim=1),
            "robot_clearance": robot_clearance,
            "overhang": overhang,
        }

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg,
        support_cfg: SceneEntityCfg,
        robot_cfg: SceneEntityCfg,
        park_joint_pos: tuple[float, ...],
        reset_assets: tuple[str, ...],
        object_box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        upright_fraction: float = 0.0,
        settle_time_s: float = 3.0,
        rest_window_s: float = 0.2,
        rest_shift: float = 0.0005,
        rest_turn: float = 0.01,
        rest_height: float = 0.10,
        rest_windows: int = 2,
        surface_names: tuple[str, ...] | None = None,
        surface_points: int | None = None,
        contact_tol: float = 0.001,
        max_overhang: float = 0.003,
    ) -> None:
        from ...newton_safety import clear_solver

        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        n = len(env_ids)
        all_ids = torch.arange(env.num_envs, device=env.device)
        origins = env.scene.env_origins
        keys = list(reset_assets)
        dropped = wp.to_torch(self.asset.data.root_state_w)[env_ids, :7].clone()
        snapshot = get_reset_state(env, all_ids, keys, is_relative=True)

        source = torch.randint(n, (env.num_envs,), device=env.device)
        source[env_ids] = torch.arange(n, device=env.device)
        drop_all = dropped[source]
        drop_all[:, :3] += origins - origins[env_ids][source]
        zero = torch.zeros(env.num_envs, 6, device=env.device)
        self.asset.write_root_pose_to_sim_index(root_pose=drop_all, env_ids=all_ids)
        self.asset.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=all_ids)

        still = torch.zeros_like(self.hold)
        ticks_per_call = env.cfg.decimation if env.sim.backend_manager.handles_decimation() else 1
        tick = env.physics_dt * ticks_per_call
        window = max(1, round(rest_window_s / tick))
        earlier = dropped
        windows_still = torch.zeros(n, dtype=torch.long, device=env.device)
        self.rest_time = torch.full((n,), float("inf"), device=env.device)  # [s] when each drop was first at rest
        for k in range(max(rest_windows, math.ceil(settle_time_s / (window * tick)))):
            for _ in range(window):
                self.robot.write_joint_position_to_sim(position=self.hold)
                self.robot.write_joint_velocity_to_sim(velocity=still)
                env.sim.step(render=False)
            env.scene.update(dt=env.step_dt)
            now = torch.nan_to_num(wp.to_torch(self.asset.data.root_state_w)[env_ids, :7], nan=1e6)
            quiet = ((now[:, :3] - earlier[:, :3]).norm(dim=1) < rest_shift) & (
                math_utils.quat_error_magnitude(now[:, 3:7], earlier[:, 3:7]) < rest_turn
            )
            windows_still = (windows_still + 1) * quiet
            earlier = now.clone()
            at_rest = windows_still >= rest_windows
            first = at_rest & torch.isinf(self.rest_time)
            now_s = torch.full_like(self.rest_time, (k + 1) * window * tick)
            self.rest_time = torch.where(first, now_s, self.rest_time)
            if at_rest.all():
                break

        state = wp.to_torch(self.asset.data.root_state_w).clone()
        finite = torch.isfinite(state).all(dim=1) & torch.isfinite(wp.to_torch(self.robot.data.joint_pos)).all(dim=1)
        if not finite.all():
            clear_solver(env, ~finite)
        state = torch.nan_to_num(state[env_ids], nan=0.0, posinf=0.0, neginf=0.0)
        table = wp.to_torch(self.support.data.root_pos_w)[env_ids, 2]
        height = state[:, 2] - table
        checks = {
            "finite": finite[env_ids],
            "still": windows_still >= rest_windows,
            "above_support": height > -0.01,
            "below_rest_height": height < rest_height,
            "near_drop": (state[:, :2] - dropped[:, :2]).norm(dim=1) < 0.15,
        }
        if self.surface_names:
            contact = self.resting_contact(env, env_ids, contact_tol)
            checks["on_one_surface"] = contact["touched"].sum(dim=1) == 1
            checks["clear_of_robot"] = contact["robot_clearance"] > contact_tol
            checks["no_overhang"] = contact["overhang"] <= max_overhang
            self.last_contact = contact
        self.last_checks = checks
        rested = torch.stack(list(checks.values())).all(dim=0)
        self.calls += 1
        self.rested_total += int(rested.sum())
        self.dropped_total += n
        for name, ok in checks.items():
            self.failed[name] = self.failed.get(name, 0) + int((~ok).sum())
        if self.calls in (1, 5, 20) or self.calls % 100 == 0:
            print(
                f"SETTLE calls={self.calls} rested={self.rested_total}/{self.dropped_total} failed={self.failed}",
                flush=True,
            )
        settled = state[:, :7].clone()

        if self.corners is not None and upright_fraction > 0.0:
            # Stand a share up on its tip, on whatever its lowest point was resting on.
            corners_w = settled[:, None, :3] + math_utils.quat_apply(
                settled[:, None, 3:7].expand(n, 8, 4).reshape(-1, 4), self.corners.repeat(n, 1)
            ).view(n, 8, 3)
            upright = rested & (torch.rand(n, device=env.device) < upright_fraction)
            yaw = math_utils.sample_uniform(-math.pi, math.pi, (n,), device=env.device)
            flat = torch.zeros_like(yaw)
            settled[upright, 0:2] = corners_w[upright].mean(dim=1)[:, 0:2]
            settled[upright, 2] = corners_w[upright, :, 2].min(dim=1).values + 0.001
            settled[upright, 3:7] = math_utils.quat_from_euler_xyz(flat, flat, yaw)[upright]
        settled[~rested] = dropped[~rested]
        settled[~rested, 2] += self.PARK_HEIGHT

        set_reset_state(env, snapshot, all_ids, keys, is_relative=True)
        self.asset.write_root_pose_to_sim_index(root_pose=settled, env_ids=env_ids)
        self.asset.write_root_velocity_to_sim_index(root_velocity=zero[:n], env_ids=env_ids)


def grasp_held_asset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    robot_cfg: SceneEntityCfg,
    gripper_coupling: dict[str, float],
    theta_range: tuple[float, float] | None = None,
    theta: torch.Tensor | None = None,
) -> None:
    """Set all coupled gripper joints together to preserve the closed-loop linkage.

    ``theta`` [rad], one driver angle per environment, replaces the draw from ``theta_range``.

    Sample the driver aperture uniformly within the driver limits.
    Optional theta_range narrows initialization to the object-specific contact aperture,
    intersected with driver limits. All coupled joints retain their native signs.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    robot: Articulation = env.scene[robot_cfg.name]
    names = list(gripper_coupling.keys())
    joint_ids = [robot.joint_names.index(n) for n in names]
    signs = torch.tensor([gripper_coupling[n] for n in names], device=env.device)

    driver_limits = wp.to_torch(robot.data.joint_pos_limits)[0, joint_ids[0]]
    lo, hi = driver_limits[0].item(), driver_limits[1].item()
    if theta_range is not None:
        if len(theta_range) != 2 or not all(math.isfinite(float(v)) for v in theta_range):
            raise ValueError("theta_range must contain two finite angles")
        lo, hi = max(lo, float(theta_range[0])), min(hi, float(theta_range[1]))
        if hi < lo:
            raise ValueError(f"theta_range {theta_range} is reversed or outside driver limits")

    if theta is None:
        theta = torch.rand(len(env_ids), device=env.device) * (hi - lo) + lo
    else:
        theta = theta.clamp(lo, hi)

    targets = theta.unsqueeze(1) * signs.unsqueeze(0)
    robot.write_joint_position_to_sim(position=targets, joint_ids=joint_ids, env_ids=env_ids)  # type: ignore


def reset_held_asset_in_gripper(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    holding_body_cfg: SceneEntityCfg,
    held_asset_cfg: SceneEntityCfg,
    held_asset_graspable_offset: Offset,
    gripper_grasp_offset: Offset,
    held_asset_inhand_range: dict[str, tuple[float, float]] | None = None,
    symmetry_id: str | None = None,
    grasp_frame_range: dict[str, tuple[float, float]] | None = None,
) -> None:
    """Place the held grasp frame at the TCP with optional in-hand pose jitter.

    ``held_asset_inhand_range`` moves the asset's root along the world axes and turns the asset about its root.
    ``grasp_frame_range`` instead moves where the hand holds the asset: the asset's grasp frame is shifted along the
    axes of the hand's grasp frame and turned about them, about the grasp point (x, y, z [m]; roll, pitch, yaw [rad]
    about x, y, z). For a parallel gripper whose grasp frame has y along the closing direction, x, z and pitch keep
    the asset's faces flat on the pads.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    robot = env.scene[holding_body_cfg.name]
    held = env.scene[held_asset_cfg.name]
    n = len(env_ids)

    ee_pos = wp.to_torch(robot.data.body_link_pos_w)[env_ids, holding_body_cfg.body_ids].view(-1, 3)
    ee_quat = wp.to_torch(robot.data.body_link_quat_w)[env_ids, holding_body_cfg.body_ids].view(-1, 4)
    grasp_quat = gripper_grasp_offset.quat_t(env.device).expand(n, -1)
    hand_pos, hand_quat = ee_pos, math_utils.quat_mul(ee_quat, grasp_quat)
    if grasp_frame_range:
        ranges = torch.tensor([grasp_frame_range.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=env.device)
        draw = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (n, 6), device=env.device)
        hand_pos = hand_pos + math_utils.quat_apply(hand_quat, draw[:, 0:3])
        turn = math_utils.quat_from_euler_xyz(draw[:, 3], draw[:, 4], draw[:, 5])
        hand_quat = math_utils.quat_mul(hand_quat, turn)
    # rod root such that its grasp point sits at the TCP with the aligned orientation.
    pos, quat = held_asset_graspable_offset.subtract(hand_pos, hand_quat)

    rng = held_asset_inhand_range or {}
    ranges = torch.tensor([rng.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=env.device)
    samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (n, 6), device=env.device)
    pos = pos + samples[:, 0:3]
    quat = math_utils.quat_mul(quat, math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5]))
    if symmetry_id is not None:
        grasp_offset = held_asset_graspable_offset.pos_t(env.device).expand(n, -1)
        grasp_pos = pos + apply(quat, grasp_offset)
        _, quat = sample_pose(pos, quat, symmetry_id)
        pos = grasp_pos - apply(quat, grasp_offset)

    held.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    held.write_root_velocity_to_sim(torch.zeros((n, 6), device=env.device), env_ids=env_ids)


def relabel_by_symmetry(
    env: ManagerBasedEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg, symmetry_id: str
) -> None:
    """Replace the asset's root pose by a random equivalent under its symmetry group, about the group's centre.

    The asset fills the same space as before, so whatever was arranged around it (a hand on its grasp frame) stays
    valid; only which of the equivalent root poses describes it changes. Placing the asset with ``symmetry_id`` before
    the hand instead moves the grasp frame to the other end of a part whose grasp frame is off its centre.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    asset = env.scene[asset_cfg.name]
    pose = wp.to_torch(asset.data.root_state_w)[env_ids, :7]
    pos, quat = sample_pose(pose[:, :3], pose[:, 3:7], symmetry_id)
    asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)


def beta_sampling_probs(
    success_rates: torch.Tensor,
    target: float = 0.5,
    kappa: float = 1.0,
    temperature: float = 2.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Weight success rates near target using a Beta kernel.

    kappa controls concentration, temperature controls softmax sharpness, and eps
    regularizes endpoint powers and logarithms.
    """
    t = max(0.0, min(1.0, target))
    k = max(0.0, kappa)
    a = 1.0 + k * t
    b = 1.0 + k * (1.0 - t)
    w = ((success_rates + eps).pow(a - 1.0) * (1.0 - success_rates + eps).pow(b - 1.0)).clamp_min(eps)
    return torch.softmax(torch.log(w + eps) / max(1.0, temperature), dim=0)


def gist_sampling_probs(
    success_rates: torch.Tensor,
    target: float = 0.66,
    kappa: float = 5.0,
    temperature: float = 2.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Sampling probabilities of the GIST kernel (arXiv 2612.22333, Eq. 9 and 10).

    ``W = (p + eps)^(kappa q) (1 - p + eps)^(kappa (1 - q))``, ``S = (W + eps)^(1 / T)`` and ``rho = S / sum S``.
    The exponents are those of :func:`beta_sampling_probs`; the difference is that ``W`` is not floored at ``eps``
    before the offset, so with a small ``eps`` cells of low predicted success keep distinct weights.
    """
    p = success_rates.double()
    w = (p + eps).pow(kappa * target) * (1.0 - p + eps).pow(kappa * (1.0 - target))
    s = (w + eps).pow(1.0 / max(1.0, temperature))
    return (s / s.sum()).to(success_rates.dtype)


class reset_strategy_chooser(ManagerTermBase):
    """Sample one reset strategy uniformly per environment and execute its event chain."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.strategies: dict[str, list] = cfg.params["strategies"]
        self.names = list(self.strategies.keys())
        probs = torch.full((len(self.names),), 1.0 / len(self.names), device=env.device, dtype=torch.float32)
        self.probs = probs / probs.sum()
        self.term_samples = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor, strategies: dict) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        n = len(env_ids)
        if n == 0:
            return

        choice = torch.multinomial(self.probs, n, replacement=True)
        self.term_samples[env_ids] = choice
        for i, name in enumerate(self.names):
            sub_ids = env_ids[choice == i]
            if sub_ids.numel() == 0:
                continue
            for term in self.strategies[name]:
                term.func(env, sub_ids, **term.params)


class reset_accumulator(ManagerTermBase):
    """Collect collision-free grasped states, then sample them on subsequent resets.

    Store states relative to environment origins, tagged by reset strategy.

    The sampler works on cells. A cell is one (bank state, vision config) pair when ``sgs_vision_term`` names the
    observation term that owns a :class:`~.vision_degradation.VisionDegradation` (``"group.term"``), over the
    configs that term enables (weight above zero; the weights are not used otherwise). Without it a cell is one
    bank state. Cell ``slot * C + c`` is bank state ``slot`` with the ``c``-th enabled config. Each reset draws a cell
    per environment, which fixes its reset state and the vision config of the episode; the episode's outcome is
    recorded on that cell. SGS weights cells by their estimated success (see :class:`~..utils.cell_success
    .TableEstimator`); disabling SGS samples cells uniformly. :attr:`success_rate` also drives the gravity curriculum.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # Instantiate each acceptance condition (CollisionAnalyzerCfg -> analyzer).
        self.acceptance_conditions = dict(cfg.params.get("acceptance_conditions", {}))
        for key, val in self.acceptance_conditions.items():
            if hasattr(val, "class_type"):
                self.acceptance_conditions[key] = val.class_type(val, env)

        self.reset_assets: list[str] = cfg.params.get("reset_assets", [])
        self.readback_asset_pair: tuple[str, str] | None = cfg.params.get("readback_asset_pair")
        self.readback_min_separation: float = float(cfg.params.get("readback_min_separation", 0.0))
        if self.readback_asset_pair is not None:
            if len(self.readback_asset_pair) != 2:
                raise ValueError(
                    f"readback_asset_pair must contain exactly two asset names, got {self.readback_asset_pair}."
                )
            if self.readback_min_separation <= 0.0:
                raise ValueError(
                    "readback_min_separation must be positive when readback_asset_pair is configured, got "
                    f"{self.readback_min_separation}."
                )
        # The solver does not exist yet when event terms are built, so simulation state cannot be read here.
        state_dim = reset_state_dim(env, self.reset_assets)
        buffer_size: int = cfg.params.get("buffer_size", 4096)
        self.buffer = StateBuffer(buffer_size, state_dim, env.device)
        self.buffer_size = buffer_size
        self.precollecting_phase = True
        self.precollect_load_path: str = cfg.params.get("precollect_load_path", "") or ""
        self.precollect_save_path: str = cfg.params.get("precollect_save_path", "") or ""
        self.precollect_max_stalled_batches = int(cfg.params.get("precollect_max_stalled_batches", 1000))
        if self.precollect_max_stalled_batches <= 0:
            raise ValueError("precollect_max_stalled_batches must be positive")
        self.balanced: bool = bool(cfg.params.get("balanced", False))

        # SGS state.
        self.sgs: bool = bool(cfg.params.get("sgs", True))
        self.sgs_target: float = cfg.params.get("sgs_target", 0.5)
        self.sgs_eps: float = float(cfg.params.get("sgs_eps", 1e-4))
        self.monitor_history_len: int = int(cfg.params.get("monitor_history_len", 100))

        chooser = cfg.params["reset_term"].func
        self.names: list[str] = list(chooser.names)
        num_tags = len(self.names)

        # Enabled vision configs, as indices into ``CONFIGS``; None without a vision degradation.
        self.vision_term: str | None = cfg.params.get("sgs_vision_term")
        config_ids = None
        if self.vision_term:
            group, term = self.vision_term.split(".")
            weights = getattr(getattr(env.cfg.observations, group), term).params["degradation"]["weights"]
            config_ids = [i for i, name in enumerate(CONFIGS) if float(weights.get(name, 0.0)) > 0.0]
            if len({float(weights[CONFIGS[i]]) for i in config_ids}) > 1:
                print("[reset_accumulator] unequal vision config weights are ignored: enabled configs are equal")
        self._init_sampler(
            buffer_size,
            env.num_envs,
            config_ids,
            env.device,
            prior_visits=float(cfg.params.get("sgs_prior_visits", 0.0)),
            group_horizon=int(cfg.params.get("sgs_group_horizon", 1000)),
            estimator=cfg.params.get("sgs_estimator", "table"),
            allow_estimator_switch=bool(cfg.params.get("sgs_allow_estimator_switch", False)),
            estimator_options={
                "seed": int(getattr(env.cfg, "seed", None) or 0),
                **{k[len("sgs_gist_") :]: v for k, v in cfg.params.items() if k.startswith("sgs_gist_")},
            },
        )

        # Per-tag quotas for balanced precollection (even split, remainder to first tags).
        base = buffer_size // num_tags
        self._quotas = torch.full((num_tags,), base, dtype=torch.long, device=env.device)
        self._quotas[: buffer_size - base * num_tags] += 1
        # Candidates drawn, candidates that passed every condition, and rejections by condition, per family.
        self.precollect_report: dict = {}

    def _init_sampler(
        self,
        buffer_size: int,
        num_envs: int,
        config_ids: list[int] | None,
        device,
        prior_visits: float = 4.0,
        group_horizon: int = 1000,
        estimator: str = "table",
        estimator_options: dict | None = None,
        allow_estimator_switch: bool = False,
    ) -> None:
        """Build the cell table: ``buffer_size`` bank states times the enabled vision configs ``config_ids``.

        Two of the ``sgs_gist_*`` options belong to the sampler and not to the estimator: ``uniform_floor``, the
        share of the GIST kernel's draws replaced by uniform draws over all cells, and ``target``, the GIST kernel's
        target success (None: ``sgs_target``). Neither touches the table estimator's sampling.
        """
        estimator_options = dict(estimator_options or {})
        self.sgs_gist_uniform_floor = float(estimator_options.pop("uniform_floor", 0.0) or 0.0)
        if not 0.0 <= self.sgs_gist_uniform_floor < 1.0:
            raise ValueError(f"sgs_gist_uniform_floor must be in [0, 1), got {self.sgs_gist_uniform_floor}")
        gist_target = estimator_options.pop("target", None)
        self.sgs_gist_target: float | None = None if gist_target is None else float(gist_target)
        if self.sgs_gist_target is not None and not 0.0 <= self.sgs_gist_target <= 1.0:
            raise ValueError(f"sgs_gist_target must be in [0, 1], got {self.sgs_gist_target}")
        # Opt-in: a checkpoint written with the table estimator may resume with the gist estimator.
        self.sgs_allow_estimator_switch = bool(allow_estimator_switch)
        self.estimator_switch: str | None = None  # "table->gist" once such a checkpoint has been loaded
        if config_ids is not None and not config_ids:
            raise ValueError("The vision degradation enables no config")
        self.config_names: list[str] = [] if config_ids is None else [CONFIGS[i] for i in config_ids]
        # ``CONFIGS`` index of each of the sampler's configs.
        self.config_ids = torch.tensor(config_ids or [0], dtype=torch.long, device=device)
        self.num_configs = len(self.config_ids)
        self.num_cells = buffer_size * self.num_configs
        self.sgs_estimator_name = estimator
        self.counts = CellSuccessCounts(
            self.num_cells, len(self.names) * self.num_configs, self.monitor_history_len, group_horizon, device
        )
        self.estimator = SGS_ESTIMATORS[estimator](
            self.counts,
            self.sgs_target,
            prior_visits,
            num_families=len(self.names),
            config_width=len(CONFIGS),
            **estimator_options,
        )
        # Scores whichever estimator runs on the last ~2000 episodes, each before the estimator learns from it.
        self.score = PrequentialScore(2000, device)
        self._calls = 0
        self._estimate: torch.Tensor | None = None
        self.sampled_slots = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        # Which of the sampler's configs each environment's current episode runs (an index into ``config_ids``).
        self.sampled_configs = torch.zeros(num_envs, dtype=torch.long, device=device)
        # Reset family of each environment's current episode (read by DAgger's per-family metrics).
        self.sampled_tags = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.last_sampling_probs = torch.ones(self.num_cells, device=device) / self.num_cells
        self._uniform_probs = self.last_sampling_probs
        # Set on the first reset after collection, when the family of every bank state is known.
        self._bound = False
        self._degradation = None

    @property
    def success_rate(self) -> torch.Tensor:
        """``(cells,)`` estimated success of every cell, in cell order (``slot * num_configs + config``).

        Its mean is what the gravity curriculum reads. A cell without outcomes carries its group's recent rate, so
        the mean follows the groups while the table is sparse and the cells themselves once they have been visited.
        """
        if self._estimate is None:
            self._estimate = self.estimator.predict()
        return self._estimate

    def cell_of(self, slots: torch.Tensor, configs: torch.Tensor) -> torch.Tensor:
        """Cell of bank states ``slots`` with the sampler's configs ``configs``."""
        return slots * self.num_configs + configs

    def slot_and_config(self, cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bank state and sampler config of ``cells``; the inverse of :meth:`cell_of`."""
        return torch.div(cells, self.num_configs, rounding_mode="floor"), cells % self.num_configs

    def record_outcomes(self, cells: torch.Tensor, outcomes: torch.Tensor) -> None:
        """Count finished episodes that ran ``cells`` with success ``outcomes`` (0 or 1)."""
        self.score.add(self.success_rate[cells], outcomes)
        self.counts.update(cells, outcomes)
        self.estimator.update(cells, outcomes)
        self._estimate = None

    def sgs_state_dict(self) -> dict:
        """Everything a resumed run needs to continue this sampler, for checkpoints."""
        return {
            "counts": self.counts.state_dict(),
            "num_cells": self.num_cells,
            "configs": list(self.config_names),
            "estimator": self.sgs_estimator_name,
            "estimator_state": self._estimator_state(),
        }

    def _estimator_state(self) -> dict:
        """The estimator's state, after it has counted the environment steps up to now."""
        env = getattr(self, "_env", None)
        if env is not None and hasattr(env, "common_step_counter"):
            self.estimator.sync(int(env.common_step_counter))
        return self.estimator.state_dict()

    def load_sgs_state_dict(self, state: dict) -> str | None:
        """Restore :meth:`sgs_state_dict`. Returns what does not fit, leaving the table untouched, or None.

        Raises when the checkpoint was written with another estimator or its estimator state does not fit: a run
        must not continue with an estimator that silently starts empty. The one exception is opt-in
        (``sgs_allow_estimator_switch``): a ``table`` checkpoint loads into a ``gist`` run. The counts are restored
        and the gist estimator starts from nothing at the load, so its uniform warm-up of ``warmup_updates`` PPO
        updates runs from the resume point; :attr:`estimator_switch` then reads ``"table->gist"``.
        """
        if not isinstance(state, dict) or "counts" not in state:
            return "not a cell table"
        saved = state.get("estimator", "table")
        switch = saved != self.sgs_estimator_name
        if switch and not (self.sgs_allow_estimator_switch and (saved, self.sgs_estimator_name) == ("table", "gist")):
            hint = (
                " Only a table checkpoint resumed with gist can switch."
                if self.sgs_allow_estimator_switch
                else " Resume with the same estimator."
            )
            raise RuntimeError(
                f"The checkpoint's reset sampler used sgs_estimator={saved!r}; this run uses"
                f" {self.sgs_estimator_name!r}.{hint}"
            )
        if state.get("configs") != list(self.config_names):
            return f"saved vision configs {state.get('configs')} differ from {list(self.config_names)}"
        if switch and self.estimator.refreshes:
            raise RuntimeError("The gist estimator has already trained; switch estimators before training starts")
        problem = self.counts.load_state_dict(state["counts"])
        if problem is None:
            if switch:
                env = getattr(self, "_env", None)
                self.estimator.restart(int(getattr(env, "common_step_counter", self.estimator._last_step)))
                self.estimator_switch = f"{saved}->{self.sgs_estimator_name}"
            else:
                self.estimator.load_state_dict(state.get("estimator_state", {}))
            self._estimate = None
        return problem

    def _bind(self, env: ManagerBasedRLEnv) -> None:
        """Group the cells by reset family and find the vision degradation the sampler sets the configs of."""
        num_tags, num_configs = len(self.names), self.num_configs
        tags = self.buffer.tags[: self.buffer_size]
        configs = torch.arange(num_configs, device=tags.device)
        self.counts.cell_group = (tags.clamp_min(0).unsqueeze(1) * num_configs + configs).flatten()
        self._group_cells = (
            torch.bincount(self.counts.cell_group, minlength=num_tags * num_configs)
            .view(num_tags, num_configs)
            .to(self.last_sampling_probs.dtype)
        )
        self._logged_tags = [i for i in range(num_tags) if self._group_cells[i].sum() > 0]
        keys = [f"SGS/{kind}/{self.names[i]}" for kind in ("success_rate", "prob") for i in self._logged_tags]
        keys += [f"SGS/{kind}/{name}" for kind in ("success_rate", "prob") for name in self.config_names]
        suffixes = [f"/{name}" for name in self.config_names] or [""]
        keys += [f"SGS/group_success/{self.names[i]}{suffix}" for i in self._logged_tags for suffix in suffixes]
        self._log_keys = keys + ["SGS/cells_visited_frac"]
        self.estimator.bind(self.buffer, self.buffer_size, self.config_ids)
        self._estimate = None
        if self.vision_term:
            degradation = getattr(env, "_vision_degradation", None)
            if degradation is None:
                raise RuntimeError(
                    f"sgs_vision_term={self.vision_term!r} but the environment has no vision degradation"
                )
            if (degradation.weights > 0).nonzero().flatten().tolist() != self.config_ids.tolist():
                raise RuntimeError("The vision degradation enables other configs than the reset sampler was built with")
            self._degradation = degradation
        self._bound = True

    def _log_values(self, probs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-family, per-config and per-group aggregates of the cell table and of the sampling probabilities."""
        shape = self._group_cells.shape
        groups = self.counts.cell_group
        estimate = torch.zeros(self._group_cells.numel(), device=probs.device).index_add_(0, groups, self.success_rate)
        estimate, prob = estimate.view(shape), torch.zeros_like(estimate).index_add_(0, groups, probs).view(shape)
        tags = self._logged_tags
        values = [(estimate.sum(1) / self._group_cells.sum(1).clamp_min(1.0))[tags], prob.sum(1)[tags]]
        if self.config_names:
            values += [estimate.sum(0) / self._group_cells.sum(0).clamp_min(1.0), prob.sum(0)]
        values += [self.estimator.group_rate().view(shape)[tags].flatten()]
        values += [(self.counts.visits > 0).to(probs.dtype).mean().unsqueeze(0)]
        log = dict(zip(self._log_keys, torch.cat(values).unbind(0)))
        # Effective number of cells sampled: the exponential of the entropy of the sampling distribution.
        log["SGS/sampling_effective_cells"] = torch.exp(-torch.xlogy(probs, probs).sum())
        return {**log, **self.score.values(), **self.estimator.log_values()}

    def _precollect(self, env: ManagerBasedRLEnv, reset_term: EventTermCfg) -> None:
        """Fill the buffer with validated, tagged candidate states over all envs."""
        all_ids = torch.arange(env.num_envs, device=env.device)
        self.buffer.set_tag_names(reset_term.func.names)
        pbar = tqdm(total=self.buffer.max_size, desc="reset_accumulator")
        stalled_batches = 0
        num_tags = len(reset_term.func.names)
        rejected = {
            name: torch.zeros(num_tags, dtype=torch.long, device=env.device) for name in self.acceptance_conditions
        }
        drawn = torch.zeros(num_tags, dtype=torch.long, device=env.device)
        passed = torch.zeros(num_tags, dtype=torch.long, device=env.device)

        def report(**extra) -> dict:
            names = reset_term.func.names
            counts = torch.bincount(self.buffer.tags[: len(self.buffer)], minlength=num_tags)
            return {
                "accepted_per_family": dict(zip(names, counts.tolist())),
                "candidates_per_family": dict(zip(names, drawn.tolist())),
                "passed_per_family": dict(zip(names, passed.tolist())),
                "rejections_by_condition": {
                    name: dict(zip(names, values.tolist())) for name, values in rejected.items()
                },
                **extra,
            }

        while not self.buffer.is_full:
            prev = len(self.buffer)
            # Generate fresh candidates (chooser -> strategy chains incl. the finger opening).
            reset_term.func(env, all_ids, **reset_term.params)
            if self.readback_asset_pair is not None:
                validate_asset_pair_reset_readback(env, all_ids, self.readback_asset_pair, self.readback_min_separation)
            # AND together every acceptance condition's bool mask.
            valid = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            candidate_tags = reset_term.func.term_samples[all_ids]
            drawn += torch.bincount(candidate_tags, minlength=num_tags)
            for name, analyzer in self.acceptance_conditions.items():
                accepted = analyzer(env, all_ids)
                rejected[name] += torch.bincount(candidate_tags[~accepted], minlength=num_tags)
                valid &= accepted
            passed += torch.bincount(candidate_tags[valid], minlength=num_tags)
            valid_ids = all_ids[valid]
            if valid_ids.numel() > 0:
                tags = candidate_tags[valid]
                states = get_reset_state(env, valid_ids, self.reset_assets, is_relative=True)
                # Balanced: keep only up to the remaining quota of each family.
                if self.balanced:
                    counts = torch.bincount(self.buffer.tags[: len(self.buffer)], minlength=num_tags)
                    remaining = (self._quotas - counts).clamp_min(0)
                    keep = torch.zeros(tags.numel(), dtype=torch.bool, device=env.device)
                    for tag in range(num_tags):
                        pos = (tags == tag).nonzero(as_tuple=True)[0]
                        keep[pos[: int(remaining[tag])]] = True
                    states, tags = states[keep], tags[keep]
                start, n = self.buffer.add(states)
                if n > 0:
                    slot_idx = torch.arange(start, start + n, device=env.device)
                    self.buffer.set_tags(slot_idx, tags[:n])
            pbar.update(len(self.buffer) - prev)
            stalled_batches = stalled_batches + 1 if len(self.buffer) == prev else 0
            if stalled_batches >= self.precollect_max_stalled_batches:
                stalled = report(consecutive_stalled_batches=stalled_batches, incomplete=True)
                if self.precollect_save_path:
                    partial = Path(self.precollect_save_path + ".partial.pt")
                    self.buffer.save(str(partial))
                    partial.with_suffix(partial.suffix + ".json").write_text(json.dumps(stalled, indent=2))
                pbar.close()
                raise RuntimeError(f"Reset precollection stalled; no acceptance criteria relaxed: {stalled}")
        self.precollect_report = report()
        print("RESET_BANK_ACCEPTANCE " + json.dumps(self.precollect_report), flush=True)
        pbar.close()
        self.precollecting_phase = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        reset_term: EventTermCfg,
        reset_assets: list[str] = [],
        acceptance_conditions: dict | None = None,
        buffer_size: int = 4096,
        balanced: bool = False,
        sgs: bool = True,
        sgs_target: float = 0.5,
        sgs_kappa: float = 1.0,
        sgs_temperature: float = 2.0,
        sgs_eps: float = 1e-4,
        sgs_prior_visits: float = 0.0,
        sgs_group_horizon: int = 1000,
        sgs_estimator: str = "table",
        sgs_gist_steps_per_update: int | None = None,
        sgs_gist_buffer: int = 1_000_000,
        sgs_gist_tau: float = 100.0,
        sgs_gist_refresh_updates: int = 5,
        sgs_gist_grad_steps: int = 20,
        sgs_gist_warmup_updates: int = 20,
        sgs_gist_batch_size: int = 4096,
        sgs_gist_learning_rate: float = 3e-4,
        sgs_gist_members: int = 5,
        sgs_gist_hidden: int = 256,
        sgs_gist_layers: int = 3,
        sgs_gist_eps: float = 1e-8,
        sgs_gist_uniform_floor: float = 0.0,
        sgs_gist_target: float | None = None,
        sgs_allow_estimator_switch: bool = False,
        sgs_vision_term: str | None = None,
        monitor_history_len: int = 100,
        success_term: str = "success",
        precollect_load_path: str = "",
        precollect_save_path: str = "",
        precollect_max_stalled_batches: int = 1000,
        readback_asset_pair: tuple[str, str] | None = None,
        readback_min_separation: float = 0.0,
    ) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if self.precollecting_phase:
            if self.precollect_load_path and os.path.exists(self.precollect_load_path):
                self.buffer.load(self.precollect_load_path)
                self.buffer.set_tag_names(reset_term.func.names)
                self.precollecting_phase = False
                print(
                    f"[reset_accumulator] loaded {len(self.buffer)} states from "
                    f"{self.precollect_load_path} (skipped runtime precollect)"
                )
            else:
                self._precollect(env, reset_term)
                if self.precollect_save_path:
                    self.buffer.save(self.precollect_save_path)
                    print(f"[reset_accumulator] saved {len(self.buffer)} states to {self.precollect_save_path}")

        if env_ids.numel() == 0:
            return

        if not self._bound:
            self._bind(env)

        prev_slots, prev_configs = self.sampled_slots[env_ids], self.sampled_configs[env_ids]
        valid = prev_slots >= 0  # skip envs that haven't sampled yet
        if self._degradation is not None:
            ran = self._degradation.config[env_ids]
            if not torch.equal(ran[valid], self.config_ids[prev_configs[valid]]):
                raise RuntimeError("An episode ran another vision config than the one the reset sampler drew for it")

        try:
            succ = env.termination_manager.get_term(success_term)[env_ids].float()
        except Exception:
            succ = None

        # The learned estimator keeps a clock of environment steps and retrains on a schedule of PPO updates, before
        # this step's outcomes are recorded. The table does nothing here.
        self._calls += 1
        if self.estimator.advance(int(getattr(env, "common_step_counter", self._calls))):
            self._estimate = None
        if succ is not None and valid.any():
            self.record_outcomes(self.cell_of(prev_slots[valid], prev_configs[valid]), succ[valid])

        if not self.sgs or self.estimator.uniform_sampling:
            probs = self._uniform_probs
        elif self.estimator.kernel_eps is None:
            probs = beta_sampling_probs(self.success_rate, sgs_target, sgs_kappa, sgs_temperature, self.sgs_eps)
        else:  # the learned estimator samples with the GIST kernel, its own eps and optionally its own target
            target = sgs_target if self.sgs_gist_target is None else self.sgs_gist_target
            eps = self.estimator.kernel_eps
            probs = gist_sampling_probs(self.success_rate, target, sgs_kappa, sgs_temperature, eps)
            if self.sgs_gist_uniform_floor > 0.0:  # every cell keeps at least floor / num_cells
                floor = self.sgs_gist_uniform_floor
                probs = (1.0 - floor) * probs + floor / self.num_cells
        self.last_sampling_probs = probs

        # Log per-family, per-config and per-group aggregates.
        if hasattr(env, "extras"):
            env.extras.setdefault("log", {}).update(self._log_values(probs))

        slot_idx, config_idx = self.slot_and_config(torch.multinomial(probs, len(env_ids), replacement=True))
        self.sampled_slots[env_ids] = slot_idx
        self.sampled_configs[env_ids] = config_idx
        self.sampled_tags[env_ids] = self.buffer.tags[slot_idx]
        if self._degradation is not None:
            # The observation manager resets after the reset events: the degradation then takes these configs.
            self._degradation.assign(env_ids, self.config_ids[config_idx])
        states = self.buffer.sample(slot_idx)
        set_reset_state(env, states, env_ids, reset_assets, is_relative=True)

        if self.readback_asset_pair is not None:
            validate_asset_pair_reset_readback(env, env_ids, self.readback_asset_pair, self.readback_min_separation)


@functools.lru_cache(maxsize=4)
def _read_sysid(usd_path: str) -> dict:
    """Load the per-joint ``sysid`` block from ``metadata.yaml`` next to the USD."""
    meta_path = os.path.join(os.path.dirname(usd_path), "metadata.yaml")
    with open(retrieve_file_path(meta_path)) as f:
        return yaml.safe_load(f)["sysid"]


class randomize_arm_from_sysid(ManagerTermBase):
    """Randomize arm joint dynamics around the sysid nominals.

    Reads per-joint ``armature`` / ``static_friction`` / ``dynamic_ratio`` /
    ``viscous_friction`` from the robot USD's ``metadata.yaml`` and writes
    ``nominal * U(scale_range)`` per env per joint each reset. Newton uses the
    randomized sliding torque (static times dynamic ratio) as its single Coulomb
    loss; the separate static breakaway threshold is not reproduced. Viscous
    damping and armature retain their calibrated values.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self.joint_ids = self.robot.find_joints(cfg.params["joint_names"])[0]
        self.actuator_name: str = cfg.params["actuator_name"]
        sysid = _read_sysid(self.robot.cfg.spawn.usd_path)
        dev = self.robot.device
        self._armature = torch.tensor(sysid["armature"], device=dev, dtype=torch.float32)
        self._static_friction = torch.tensor(sysid["static_friction"], device=dev, dtype=torch.float32)
        self._dynamic_ratio = torch.tensor(sysid["dynamic_ratio"], device=dev, dtype=torch.float32)
        self._viscous_friction = torch.tensor(sysid["viscous_friction"], device=dev, dtype=torch.float32)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg,
        joint_names: list[str],
        actuator_name: str,
        scale_range: tuple[float, float] = (0.8, 1.2),
    ):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        dev = self.robot.device
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device=dev)
        n, nj = len(env_ids), len(self.joint_ids)
        lo, hi = scale_range

        def _s(nominal: torch.Tensor) -> torch.Tensor:
            return nominal * (lo + torch.rand(n, nj, device=dev) * (hi - lo))

        sfric = _s(self._static_friction)
        self.robot.write_joint_armature_to_sim(_s(self._armature), joint_ids=self.joint_ids, env_ids=env_ids)
        self.robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=torch.minimum(_s(self._dynamic_ratio) * sfric, sfric),
            joint_viscous_friction_coeff=_s(self._viscous_friction),
            joint_ids=self.joint_ids,
            env_ids=env_ids,
        )


class randomize_rel_cartesian_osc_gains(ManagerTermBase):
    """Randomize the RelCartesianOSC action's Kp/Kd around its defaults.

    Scales the action's default Kp and damping ratio by ``U(scale_range)`` (XYZ and
    RPY independently) each reset; ``Kd = 2*sqrt(Kp)*damping_ratio``.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._action_name: str = cfg.params["action_name"]

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        action_name: str,
        scale_range: tuple[float, float] = (0.8, 1.2),
    ):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        term = env.action_manager._terms.get(action_name)
        dev = env.device
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device=dev)
        n = len(env_ids)
        lo, hi = scale_range

        def _u():
            return lo + torch.rand(n, 1, device=dev) * (hi - lo)

        kp = term._kp_default.unsqueeze(0).repeat(n, 1)
        kp[:, :3] *= _u()
        kp[:, 3:] *= _u()
        dr = term._damping_ratio_default.unsqueeze(0).repeat(n, 1)
        dr[:, :3] *= _u()
        dr[:, 3:] *= _u()
        term._kp[env_ids] = kp
        term._kd[env_ids] = 2.0 * torch.sqrt(kp) * dr
