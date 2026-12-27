# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset steps that start an episode just before a grasp, for any held part.

They read the part's collision mesh and the gripper's pad bodies and nothing else about the part: no named faces, no
per-part grasp tables. :class:`touch_grasp` leaves the pads a set gap short of a part that is already between
them; :class:`top_down_pinch` puts the hand over a part at rest, lined up to pinch it from above.
"""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import warp as wp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim.utils import get_first_matching_child_prim

from ..utils import mesh_ops
from ..utils.collision_analyzer_cfg import CollisionAnalyzerCfg
from .events import grasp_held_asset, reset_ee_pose_uniform

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg

    from ..assembly_keypoints import Offset


def surface_points(env: ManagerBasedEnv, asset_name: str, num_points: int) -> torch.Tensor:
    """``(num_points, 3)`` points on the collision surface of a single-body asset, in its root frame [m]."""
    from pxr import UsdPhysics

    asset = env.scene[asset_name]
    body = asset.body_names[0]
    prim = get_first_matching_child_prim(
        asset.cfg.prim_path.replace("env_[^/]+", "env_0", 1).replace(".*", "0", 1),
        predicate=lambda p: p.GetName() == body and p.HasAPI(UsdPhysics.RigidBodyAPI),
    )
    points = mesh_ops.sample_object_point_cloud(
        num_envs=env.num_envs,
        num_points=num_points,
        prim_path_pattern=str(prim.GetPath()).replace("env_0", "env_.*", 1),
        device=env.device,
        replicate_physics=env.scene.cfg.replicate_physics,
    )
    if points is None:
        raise ValueError(f"'{asset_name}' has no collision geometry to sample")
    return points.view(env.num_envs, num_points, 3)[0].clone()


class PadClearance:
    """Signed distance [m] from each gripper pad body to the held part; negative when the pad is inside it.

    Measured from ``num_points`` points on each pad body's collision surface to the part's collision mesh, so it holds
    for any part shape and any angle between pads and part.
    """

    def __init__(self, env: ManagerBasedEnv, pad_cfg: SceneEntityCfg, held_asset_cfg: SceneEntityCfg, num_points: int):
        cfg = CollisionAnalyzerCfg(
            num_points=num_points,
            max_dist=0.5,
            min_dist=-1.0,  # non-zero: signed distances
            asset_cfg=pad_cfg,
            obstacle_cfgs=[SceneEntityCfg(held_asset_cfg.name)],
        )
        self.analyzer = cfg.class_type(cfg, env)
        self.robot = env.scene[pad_cfg.name]
        self.body_ids: list[int] = self.analyzer.body_ids_list
        if len(self.body_ids) != 2:
            raise ValueError(f"Expected two pad bodies with collision geometry, got {len(self.body_ids)}")
        self.num_points = num_points

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor) -> torch.Tensor:
        """``(len(env_ids), 2)`` clearance of each pad."""
        self.analyzer(env, env_ids)
        n = len(env_ids)
        signs = wp.to_torch(self.analyzer.wp_signs)[: n * 2 * self.num_points]
        return signs.view(n, 2, self.num_points).amin(dim=2).clone()

    def points_w(self, env_ids: torch.Tensor) -> torch.Tensor:
        """``(len(env_ids), 2, num_points, 3)`` the pad surface points in the world."""
        n, m = len(env_ids), self.num_points
        pos = wp.to_torch(self.robot.data.body_link_pos_w)[env_ids][:, self.body_ids]
        quat = wp.to_torch(self.robot.data.body_link_quat_w)[env_ids][:, self.body_ids]
        local = self.analyzer.local_pts[env_ids]
        rotated = math_utils.quat_apply(quat[:, :, None].expand(n, 2, m, 4).reshape(-1, 4), local.reshape(-1, 3))
        return pos[:, :, None] + rotated.view(n, 2, m, 3)

    def closing_axis(self, env_ids: torch.Tensor) -> torch.Tensor:
        """``(len(env_ids), 3)`` unit vector from the second pad to the first, between the centres of their surfaces."""
        centres = self.points_w(env_ids).mean(dim=2)
        return torch.nn.functional.normalize(centres[:, 0] - centres[:, 1], dim=1)


class _FingerSearch(reset_ee_pose_uniform):
    """Shared by the two grasp starts: the pads' clearance to the part and a search over the finger opening."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        if cfg.params.get("pose_range") is None:  # the manager fills unset arguments with their None default
            cfg.params["pose_range"] = {}
        super().__init__(cfg, env)
        params = cfg.params
        self.held = env.scene[params["held_asset_cfg"].name]
        self.clearance = PadClearance(env, params["pad_cfg"], params["held_asset_cfg"], int(params["pad_points"]))
        self.coupling: dict[str, float] = params["gripper_coupling"]
        self._robot_cfg = SceneEntityCfg(params["robot_ik_cfg"].name)
        self.ee_id: int = self.robot.find_bodies(params["robot_ik_cfg"].body_names)[0][0]
        self._driver = self.robot.joint_names.index(next(iter(self.coupling)))
        # Whether each environment's latest candidate could be built; read by :func:`start_pose_feasible`.
        self.accepted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # What the latest candidate was built as, for read-backs: finger angle [rad] and each pad's clearance [m].
        self.last_theta = torch.zeros(env.num_envs, device=env.device)
        self.last_clearance = torch.zeros(env.num_envs, 2, device=env.device)

    def _driver_limits(self) -> tuple[float, float]:
        limits = wp.to_torch(self.robot.data.joint_pos_limits)[0, self._driver]
        return float(limits[0]), float(limits[1])

    def _set_fingers(self, env: ManagerBasedEnv, env_ids: torch.Tensor, theta: torch.Tensor) -> None:
        grasp_held_asset(env, env_ids, self._robot_cfg, self.coupling, theta=theta)

    def _close_until(
        self, env: ManagerBasedEnv, env_ids: torch.Tensor, target: torch.Tensor, total: bool, iterations: int = 14
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Close the fingers until the pads' clearance to the part comes down to ``target`` [m], and leave them there.

        The clearance is the two pads' sum (``total``) or the smaller of the two. Returns the driver angle [rad], each
        pad's clearance there and whether the clearance comes down to the target at all (it does not when the part is
        not between the pads; the fingers are then left fully closed).
        """

        def measure(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            self._set_fingers(env, env_ids, theta)
            clear = self.clearance(env, env_ids)
            return clear, clear.sum(dim=1) if total else clear.amin(dim=1)

        low, high = self._driver_limits()
        lo = torch.full((len(env_ids),), low, device=env.device)
        hi = torch.full_like(lo, high)
        reached = measure(hi)[1] <= target
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            wider = measure(mid)[1] > target
            lo, hi = torch.where(wider, mid, lo), torch.where(wider, hi, mid)
        theta = torch.where(reached, lo, hi)  # the open side of the crossing
        clear, _ = measure(theta)
        return theta, clear, reached

    def _ee_pose(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = wp.to_torch(self.robot.data.body_link_pos_w)[env_ids, self.ee_id]
        quat = wp.to_torch(self.robot.data.body_link_quat_w)[env_ids, self.ee_id]
        return pos.clone(), quat.clone()


class touch_grasp(_FingerSearch):
    """Close the fingers on a part that is already between the pads until they touch it.

    Runs after the steps that place the part and the hand. ``gap_range`` [m] is the range of the total gap left, both
    pads' clearance added up, drawn uniformly per environment; keep it a few hundredths of a millimetre, so the pads
    neither press into the part nor leave it room to fall. The gap is measured across whatever the pads face, so the
    part may sit at any angle in the hand. Nothing holds the part until the fingers are driven closed: see
    :func:`starts_holding_part`.

    The part is first centred between the pads, since a part nearer to one pad would be pushed aside by it before the
    other arrives: ``centre_by="hand"`` moves the hand along its closing axis (for a part that has its place, such as
    one in its socket) and ``"part"`` moves the part (for a part that was placed into the hand).

    A candidate is rejected (see :func:`start_pose_feasible`) when the part is not between the pads, when a pad is
    left closer than ``min_pad_clearance`` [m], or, with ``max_tilt`` [rad], when the hand's approach axis is further
    than that from the approach axis of the part's grasp frame (``held_asset_grasp_offset``): a hand askew to the part
    meets it on its edges, and closing then turns the part in the pads.
    """

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        robot_ik_cfg: SceneEntityCfg,
        pad_cfg: SceneEntityCfg,
        held_asset_cfg: SceneEntityCfg,
        gripper_coupling: dict[str, float],
        gap_range: tuple[float, float],
        centre_by: str = "hand",
        centre_rounds: int = 2,
        min_pad_clearance: float = 0.0,
        pad_points: int = 4096,
        ik_iterations: int = 12,
        max_tilt: float | None = None,
        held_asset_grasp_offset: Offset | None = None,
        gripper_grasp_offset: Offset | None = None,
        pose_range: dict[str, tuple[float, float]] | None = None,  # unused: the hand is already placed
    ) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if centre_by not in ("hand", "part"):
            raise ValueError(f"centre_by must be 'hand' or 'part', got {centre_by!r}")
        n = len(env_ids)
        if self.solver is None:
            self.solver = self._solver_cfg.class_type(self._solver_cfg, env)
        gap = math_utils.sample_uniform(gap_range[0], gap_range[1], (n,), device=env.device)
        between = torch.ones(n, dtype=torch.bool, device=env.device)
        for _ in range(centre_rounds):
            # Close until the nearer pad is half the gap away; the part is then off centre by half the difference.
            clear, reached = self._close_until(env, env_ids, 0.5 * gap, total=False)[1:]
            between &= reached
            shift = 0.5 * (clear[:, 1] - clear[:, 0]).unsqueeze(1) * self.clearance.closing_axis(env_ids)
            shift[~reached] = 0.0
            if centre_by == "hand":
                pos, quat = self._ee_pose(env_ids)
                self._solve_ik(env_ids, pos + shift, quat, ik_iterations)
            else:
                pose = wp.to_torch(self.held.data.root_state_w)[env_ids, :7].clone()
                pose[:, :3] -= shift
                self.held.write_root_pose_to_sim(pose, env_ids=env_ids)
        theta, clear, reached = self._close_until(env, env_ids, gap, total=True)
        self.accepted[env_ids] = between & reached & (clear.amin(dim=1) >= min_pad_clearance)
        self.last_theta[env_ids] = theta
        self.last_clearance[env_ids] = clear
        if max_tilt is not None:
            tilt = self.grasp_tilt(env_ids, held_asset_grasp_offset, gripper_grasp_offset)
            self.accepted[env_ids] &= tilt <= max_tilt

    def grasp_tilt(self, env_ids: torch.Tensor, held_asset_grasp_offset: Offset, gripper_grasp_offset: Offset):
        """Angle [rad] between the hand's approach axis and that of the part's grasp frame, whichever way it points."""
        z = torch.tensor([0.0, 0.0, 1.0], device=env_ids.device).expand(len(env_ids), 3)
        hand_quat = math_utils.quat_mul(
            self._ee_pose(env_ids)[1], gripper_grasp_offset.quat_t(env_ids.device).expand(len(env_ids), 4)
        )
        part_quat = math_utils.quat_mul(
            wp.to_torch(self.held.data.root_state_w)[env_ids, 3:7],
            held_asset_grasp_offset.quat_t(env_ids.device).expand(len(env_ids), 4),
        )
        cos = (math_utils.quat_apply(hand_quat, z) * math_utils.quat_apply(part_quat, z)).sum(dim=1).abs()
        return torch.acos(cos.clamp(max=1.0))


class top_down_pinch(_FingerSearch):
    """Put the hand over a part at rest, pointing straight down, lined up to pinch it from above.

    The pinch is worked out from the part's collision surface as it lies, with no named faces: the pads close across
    the part's narrowest horizontal width, the hand is centred on the part across and along that direction, and the
    grasp point is at the part's mid-height, raised if needed so that the fingertips, once closed on the part, clear
    whatever the part rests on by ``fingertip_margin`` [m]. Parts of equal width in several directions take any of
    them.

    The start is that pose moved by up to ``xy_jitter`` [m] along world x and y, turned by up to ``yaw_jitter`` [rad]
    about the vertical and raised by a height drawn from ``raise_range`` [m]. The fingers start at a driver angle
    drawn uniformly between fully open and, with ``fingers="clear"``, the angle that leaves the nearer pad
    ``finger_clearance`` [m] off the part, or, with ``fingers="any"``, fully closed.

    A candidate is rejected (see :func:`start_pose_feasible`) when the part is wider than the open gripper in every
    horizontal direction, or, with ``fingers="clear"``, when the part is not between the pads.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.part_points = surface_points(env, cfg.params["held_asset_cfg"].name, int(cfg.params["part_points"]))
        # Built on the first call, when the solver exists: driver angle -> pad gap and fingertip depth [m].
        self._gripper_table: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.last_width = torch.zeros(env.num_envs, device=env.device)

    def _measure_gripper(self, env: ManagerBasedEnv, env_ids: torch.Tensor, grasp_offset: Offset, steps: int = 33):
        """Tabulate the gap between the pads and how far the fingertips reach below the grasp point, by driver angle."""
        low, high = self._driver_limits()
        thetas = torch.linspace(low, high, steps, device=env.device)
        one = env_ids[:1]
        gaps, depths = [], []
        for theta in thetas:
            self._set_fingers(env, one, theta.view(1))
            pos, quat = self._ee_pose(one)
            quat = math_utils.quat_mul(quat, grasp_offset.quat_t(env.device))
            points = self.clearance.points_w(one)[0] - pos  # (2, P, 3)
            local = math_utils.quat_apply_inverse(quat.expand(points.shape[0] * points.shape[1], 4), points.view(-1, 3))
            local = local.view(2, -1, 3)
            # Grasp frame: y is the closing axis, z runs from the fingertips to the wrist.
            upper, lower = (0, 1) if local[0, :, 1].mean() > local[1, :, 1].mean() else (1, 0)
            gaps.append(local[upper, :, 1].amin() - local[lower, :, 1].amax())
            depths.append(-local[:, :, 2].amin())
        self._gripper_table = (thetas, torch.stack(gaps), torch.stack(depths))

    def _theta_for_gap(self, gap: torch.Tensor) -> torch.Tensor:
        """Driver angle at which the pads are ``gap`` [m] apart (the gap shrinks as the angle grows)."""
        thetas, gaps, _ = self._gripper_table
        index = torch.searchsorted(-gaps, -gap.clamp(gaps[-1], gaps[0])).clamp(1, len(gaps) - 1)
        g0, g1 = gaps[index - 1], gaps[index]
        return thetas[index - 1] + (thetas[index] - thetas[index - 1]) * (g0 - gap.clamp(gaps[-1], gaps[0])) / (g0 - g1)

    def _fingertip_depth(self, theta: torch.Tensor) -> torch.Tensor:
        thetas, _, depths = self._gripper_table
        index = torch.searchsorted(thetas, theta.clamp(thetas[0], thetas[-1])).clamp(1, len(thetas) - 1)
        t0, t1 = thetas[index - 1], thetas[index]
        return depths[index - 1] + (depths[index] - depths[index - 1]) * (theta - t0) / (t1 - t0)

    def pinch_pose(
        self, points: torch.Tensor, coarse_steps: int = 36, fine_steps: int = 21, tie: float = 0.0005
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Where to pinch parts whose surface points in the world are ``points`` ``(n, P, 3)``.

        Returns the closing direction ``(n, 2)`` (horizontal, unit), the part's width along it, the pinch centre
        ``(n, 2)`` in x and y, and the part's lowest and highest point.
        """
        n, device = points.shape[0], points.device
        xy = points[:, :, :2]

        def widths(angles: torch.Tensor) -> torch.Tensor:  # angles (n, K) -> widths (n, K)
            directions = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
            along = torch.einsum("npc,nkc->npk", xy, directions)
            return along.amax(dim=1) - along.amin(dim=1)

        step = math.pi / coarse_steps
        coarse = (torch.arange(coarse_steps, device=device) * step).expand(n, -1)
        width = widths(coarse)
        # Any of the directions that tie for narrowest, so a round part is pinched from every side.
        tied = width <= width.amin(dim=1, keepdim=True) + tie
        pick = torch.where(tied, torch.rand_like(width), torch.full_like(width, -1.0)).argmax(dim=1)
        fine = coarse.gather(1, pick[:, None]) + torch.linspace(-step, step, fine_steps, device=device)
        width = widths(fine)
        best = width.argmin(dim=1, keepdim=True)
        angle = fine.gather(1, best).squeeze(1)
        closing = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
        across = torch.stack([-closing[:, 1], closing[:, 0]], dim=-1)
        along, side = torch.einsum("npc,nc->np", xy, closing), torch.einsum("npc,nc->np", xy, across)
        centre = 0.5 * (along.amax(dim=1) + along.amin(dim=1)).unsqueeze(1) * closing
        centre = centre + 0.5 * (side.amax(dim=1) + side.amin(dim=1)).unsqueeze(1) * across
        heights = points[:, :, 2]
        return closing, width.gather(1, best).squeeze(1), centre, heights.amin(dim=1), heights.amax(dim=1)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        robot_ik_cfg: SceneEntityCfg,
        pad_cfg: SceneEntityCfg,
        held_asset_cfg: SceneEntityCfg,
        gripper_grasp_offset: Offset,
        gripper_coupling: dict[str, float],
        xy_jitter: float = 0.0,
        yaw_jitter: float = 0.0,
        raise_range: tuple[float, float] = (0.0, 0.0),
        fingers: str = "clear",
        finger_clearance: float = 0.0015,
        fingertip_margin: float = 0.001,
        part_points: int = 1024,
        pad_points: int = 4096,
        ik_iterations: int = 30,
        pose_range: dict[str, tuple[float, float]] | None = None,  # unused: the hand's place follows from the part
    ) -> None:
        if fingers not in ("clear", "any"):
            raise ValueError(f"fingers must be 'clear' or 'any', got {fingers!r}")
        env_ids = self._seed_arm(env, env_ids)
        n, device = len(env_ids), env.device
        if self._gripper_table is None:
            self._measure_gripper(env, env_ids, gripper_grasp_offset)
        max_gap = self._gripper_table[1][0]

        part_pos = wp.to_torch(self.held.data.root_pos_w)[env_ids]
        part_quat = wp.to_torch(self.held.data.root_quat_w)[env_ids]
        m = self.part_points.shape[0]
        points = part_pos[:, None] + math_utils.quat_apply(
            part_quat[:, None].expand(n, m, 4).reshape(-1, 4), self.part_points.repeat(n, 1)
        ).view(n, m, 3)
        closing, width, centre, lowest, highest = self.pinch_pose(points)
        feasible = torch.isfinite(points).all(dim=2).all(dim=1) & (width + 2.0 * finger_clearance <= max_gap)

        # Grasp point at mid-height, or as low as the closed fingertips allow.
        depth = self._fingertip_depth(self._theta_for_gap(width))
        height = torch.maximum(0.5 * (lowest + highest), lowest + depth + fingertip_margin)
        height = height + math_utils.sample_uniform(raise_range[0], raise_range[1], (n,), device=device)
        offset = math_utils.sample_uniform(-xy_jitter, xy_jitter, (n, 2), device=device)
        yaw = math_utils.sample_uniform(-yaw_jitter, yaw_jitter, (n,), device=device)
        yaw = yaw + math.pi * (torch.rand(n, device=device) < 0.5)  # either way round fits a two-finger hand
        angle = torch.atan2(closing[:, 1], closing[:, 0]) + yaw
        zero, one = torch.zeros(n, device=device), torch.ones(n, device=device)
        closing_w = torch.stack([torch.cos(angle), torch.sin(angle), zero], dim=-1)
        up = torch.stack([zero, zero, one], dim=-1)
        across_w = torch.cross(closing_w, up, dim=-1)
        # Grasp-frame axes in the world: x across the pads, y the closing axis, z from the fingertips to the wrist.
        grasp_quat = math_utils.quat_from_matrix(torch.stack([across_w, closing_w, up], dim=-1))
        offset_inv = math_utils.quat_inv(gripper_grasp_offset.quat_t(device)).expand(n, 4)
        hand_quat = math_utils.quat_mul(grasp_quat, offset_inv)
        hand_pos = torch.cat([centre + offset, height.unsqueeze(1)], dim=1)
        hand_pos = torch.nan_to_num(hand_pos, nan=0.0, posinf=0.0, neginf=0.0)
        self._solve_ik(env_ids, hand_pos, hand_quat, ik_iterations)

        low, high = self._driver_limits()
        if fingers == "clear":
            aim = torch.full((n,), finger_clearance, device=device)
            limit, clear, reached = self._close_until(env, env_ids, aim, False)
            feasible &= reached
        else:
            limit = torch.full((n,), high, device=device)
        theta = low + torch.rand(n, device=device) * (limit - low)
        self._set_fingers(env, env_ids, theta)
        self.accepted[env_ids] = feasible
        self.last_theta[env_ids] = theta
        self.last_clearance[env_ids] = self.clearance(env, env_ids)
        self.last_width[env_ids] = width


def _family_steps(env: ManagerBasedEnv):
    """The reset chooser, and for each family the step functions of its chain."""
    chooser = env.event_manager.get_term_cfg("reset_positioning").func.cfg.params["reset_term"].func
    return chooser, {name: [step.func for step in chooser.strategies[name]] for name in chooser.names}


def starts_holding_part(env: ManagerBasedEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Whether each environment's episode starts from a family that leaves the part touching both pads.

    Those are the families whose last step is :class:`touch_grasp`. For a gripper action to ask at its reset, which
    runs after the reset events: such a start is held only if the fingers are driven closed from the first step.
    """
    bank = env.event_manager.get_term_cfg("reset_positioning").func
    chooser, families = _family_steps(env)
    held = torch.tensor([isinstance(families[name][-1], touch_grasp) for name in chooser.names], device=env.device)
    return held[bank.sampled_tags[env_ids]]


def start_pose_feasible(env: ManagerBasedEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Acceptance check: every step of the candidate's family that judges its own result accepted it.

    Such steps (:class:`touch_grasp`, :class:`top_down_pinch`) keep an ``accepted`` flag per environment.
    """
    chooser, families = _family_steps(env)
    ok = torch.ones(len(env_ids), dtype=torch.bool, device=env.device)
    for tag, name in enumerate(chooser.names):
        mine = chooser.term_samples[env_ids] == tag
        for func in families[name]:
            if isinstance(getattr(func, "accepted", None), torch.Tensor):
                ok &= ~mine | func.accepted[env_ids]
    return ok


def hand_reached_target(
    env: ManagerBasedEnv, env_ids: torch.Tensor, max_pos_error: float = 0.002, max_rot_error: float = 0.035
) -> torch.Tensor:
    """Acceptance check: the inverse kinematics of every hand placement in the candidate's family converged.

    The hand ended within ``max_pos_error`` [m] and ``max_rot_error`` [rad] of where the step aimed it.
    """
    chooser, families = _family_steps(env)
    ok = torch.ones(len(env_ids), dtype=torch.bool, device=env.device)
    for tag, name in enumerate(chooser.names):
        mine = chooser.term_samples[env_ids] == tag
        for func in families[name]:
            if isinstance(func, reset_ee_pose_uniform):
                reached = (func.ik_pos_error[env_ids] < max_pos_error) & (func.ik_rot_error[env_ids] < max_rot_error)
                ok &= ~mine | reached
    return ok
