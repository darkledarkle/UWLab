# SPDX-License-Identifier: BSD-3-Clause
"""Sample a rod pose first and solve the articulated hand onto its single pair of flats."""

import json
import math
from pathlib import Path

import torch
import warp as wp
from isaaclab.utils import math as mu

from ...newton_safety import clear_solver
from ..assembly_keypoints import KEYED_BORE_RADIUS, KEYED_MOUTH_CHAMFER, KEYED_SLOT_HALF_WIDTH
from ..utils.state_ops import get_reset_state, set_reset_state
from .events import (
    grasp_held_asset, reset_accumulator, reset_ee_pose_for_pickup, reset_ee_pose_on_grasp_keypoint, reset_ee_pose_uniform,
    reset_object_pose_uniform,
)

# The outer key corner touches the side of the chamfered slot at this angle.
SLOT_WINDOW = (
    math.asin((KEYED_SLOT_HALF_WIDTH + KEYED_MOUTH_CHAMFER) / math.hypot(0.012, 0.0025))
    - math.atan2(0.0025, 0.012)
)
REST_ANGLE_MARGIN = math.radians(2)
REST_DEPTH = 0.006
BOARD_HALF_WIDTH = 0.075


def rest_pose_valid(tip_in_board, key_axis_in_board):
    angle = torch.atan2(key_axis_in_board[:, 1], key_axis_in_board[:, 0]).abs()
    return (
        ((tip_in_board[:, 2] + REST_DEPTH).abs() <= 0.00025)
        & (tip_in_board[:, :2].norm(dim=1) <= KEYED_BORE_RADIUS - 0.008)
        & (angle >= SLOT_WINDOW + REST_ANGLE_MARGIN)
    )


def clear_rest_pose(root, basis):
    """Lift the protruding key clear of the face and test the submerged round shaft."""
    # Both inner key corners meet the circular shaft at y=±2.5 mm. Bound the
    # entire protrusion by its prism from those corners to the outer face.
    zx, zy, zz = basis[:, 2, :].unbind(1)
    inner_x = math.sqrt(0.008 ** 2 - 0.0025 ** 2)
    key_lowest = root[:, 2] + torch.minimum(zx * inner_x, zx * 0.012) - zy.abs() * 0.0025
    key_lowest += torch.minimum(zz * -0.020, torch.zeros_like(zz))
    lift = (0.000002 - key_lowest).clamp_min(0)

    axis = basis[:, :, 2]
    tip = root - 0.026 * axis
    settled_ok = rest_pose_valid(tip, basis[:, :, 0])
    tip[:, 2] += lift
    # A tilted shaft disk can extend R*sin(tilt) below its centre. Only disks
    # between the tip and this upper axis point can reach the board. The norm
    # of their XY centres attains its maximum at one of the segment ends.
    radius = 0.008
    axial_span = ((radius * axis[:, :2].norm(dim=1) - tip[:, 2]) / zz.clamp_min(1e-6)).clamp_min(0)
    last = tip[:, :2] + axial_span[:, None] * axis[:, :2]
    extent = radius + torch.maximum(last.norm(dim=1), tip[:, :2].norm(dim=1))
    # The inscribed circle of the 128-sided bore is conservative at all yaws.
    shaft_fits = (zz > 0) & (extent < KEYED_BORE_RADIUS * math.cos(math.pi / 128))
    return lift, settled_ok & rest_pose_valid(tip, basis[:, :, 0]) & shaft_fits


def drop_beside_board(env, env_ids, asset_cfg, support_cfg, pose_range, xy_anchor_cfg, height_reference_z):
    """Drop left or right of the board in world X, within reach and clear of the table edges."""
    positive = torch.rand(len(env_ids), device=env.device) < 0.5
    # At the allowed board yaws, its projected half-width is at most 92 mm.
    # A tumbling peg fits within a 29 mm radius, leaving at least 14 mm clear.
    for ids, x_range in ((env_ids[positive], (0.135, 0.150)), (env_ids[~positive], (-0.150, -0.135))):
        if len(ids):
            reset_object_pose_uniform(
                env, ids, asset_cfg, support_cfg,
                {**pose_range, "x": x_range, "y": (-0.04, 0.04)}, xy_anchor_cfg=xy_anchor_cfg,
                height_reference_z=height_reference_z,
            )


def place_at_slot(env, env_ids, on_board, hover_range=None, seat_height=None, grasp_offset=None):
    """Sample a near-hole grasp or rest the misaligned key on the board face in board coordinates."""
    n = len(env_ids)
    board, rod = env.scene["nistboard"], env.scene["rod"]
    board_p = wp.to_torch(board.data.root_link_pos_w)[env_ids]
    board_q = wp.to_torch(board.data.root_link_quat_w)[env_ids]
    yaw = torch.empty(n, device=env.device).uniform_(SLOT_WINDOW + REST_ANGLE_MARGIN if on_board else 0.0, math.pi)
    yaw *= torch.where(torch.rand_like(yaw) < 0.5, -1, 1)
    zero = torch.zeros_like(yaw)
    quat = mu.quat_from_euler_xyz(zero, zero, yaw)
    pos = torch.zeros(n, 3, device=env.device)
    if on_board:
        pos[:, 2] = 0.026 - REST_DEPTH  # key underside at the board face
    else:
        # The template draws TCP height above the seat and pitch about a nominal
        # down-facing hand. Subtract the keyed rod's grasp offset to get its root.
        pitch = torch.empty_like(yaw).uniform_(*hover_range["pitch"]) - math.pi / 2
        quat = mu.quat_from_euler_xyz(zero, pitch, yaw)
        for i, axis in enumerate(("x", "y", "z")):
            pos[:, i].uniform_(*hover_range[axis])
        # The rectangular hover applies its XYZ jitter along the world axes.
        pos = mu.quat_apply_inverse(board_q, pos)
        pos[:, 2] += seat_height
        pos -= mu.quat_apply(quat, grasp_offset.pos_t(env.device).expand(n, -1))
    pos, quat = mu.combine_frame_transforms(board_p, board_q, pos, quat)
    rod.write_root_pose_to_sim(torch.cat((pos, quat), dim=1), env_ids=env_ids)
    rod.write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)


def _ik_reached(robot, joint_ids, ee_id, ids, pos, target, max_shift=0.0004, max_turn=math.radians(1)):
    actual_p = wp.to_torch(robot.data.body_link_pos_w)[ids, ee_id]
    actual_q = wp.to_torch(robot.data.body_link_quat_w)[ids, ee_id]
    ok = (actual_p - pos).norm(dim=1) < max_shift
    ok &= mu.quat_error_magnitude(actual_q, target) < max_turn
    # The reset-state serializer stores joints in [-pi, pi]. Test both the IK
    # winding and the one that will actually be written back during an episode.
    joints = wp.to_torch(robot.data.joint_pos)[ids][:, joint_ids]
    limits = wp.to_torch(robot.data.joint_pos_limits)[ids][:, joint_ids]
    wrapped = torch.remainder(joints + math.pi, 2 * math.pi) - math.pi
    for qpos in (joints, wrapped):
        ok &= ((qpos >= limits[:, :, 0]) & (qpos <= limits[:, :, 1])).all(dim=1)
    return ok


class pivot_hand_on_flats(reset_ee_pose_on_grasp_keypoint):
    """Use the POMDP's pivoted in-air grasp and check the actual TCP after IK."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ee_id = self.robot.find_bodies(cfg.params["robot_ik_cfg"].body_names)[0][0]
        self.ik_solved = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.accepted = self.ik_solved

    def _solve_ik(self, env_ids, pos_w, quat_w, ik_iterations):
        # The original in-air sampler pivots at a tip-origin peg's root. Keep
        # the sampled tip at the same place for this midpoint-origin rod.
        root_pos = wp.to_torch(self.held.data.root_link_pos_w)[env_ids]
        root_quat = wp.to_torch(self.held.data.root_link_quat_w)[env_ids]
        tip = root_pos.new_tensor([0.0, 0.0, -0.026]).expand_as(root_pos)
        shift = tip - mu.quat_apply(root_quat, tip)
        self.held.write_root_pose_to_sim(torch.cat((root_pos + shift, root_quat), dim=1), env_ids=env_ids)
        pos_w = pos_w + shift
        super()._solve_ik(env_ids, pos_w, quat_w, ik_iterations)
        self.ik_solved[env_ids] = _ik_reached(self.robot, self.joint_ids, self.ee_id, env_ids, pos_w, quat_w)


class place_hand_on_flats(reset_ee_pose_uniform):
    """Put pads at the centre of the machined flats. Either pad may meet the +Y face."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.rod = env.scene["rod"]
        self.base_id = self.robot.body_names.index("robotiq_base_link")
        self.ee_id = self.robot.find_bodies(cfg.params["robot_ik_cfg"].body_names)[0][0]
        self.ik_solved = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.accepted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self, env, env_ids, robot_ik_cfg, pose_range, grasp_offset, touch_theta, gripper_coupling,
        reset_assets, ik_iterations, on_board=False,
    ):
        ok = self._place(env, env_ids, robot_ik_cfg, grasp_offset, touch_theta, gripper_coupling, ik_iterations)
        self.ik_solved[env_ids] = ok
        if on_board and ok.any():
            reachable = ok.nonzero(as_tuple=True)[0]
            rested = self._settle_face_rest(env, env_ids[reachable], reset_assets)
            ok[reachable] = rested
            settled = reachable[rested]
            if len(settled):
                # Soft pad compression in the solver is unsuitable as an initial
                # overlap. Fit the calibrated touch aperture to the *settled* rod.
                ok[settled] = self._place(
                    env, env_ids[settled], robot_ik_cfg, grasp_offset, touch_theta, gripper_coupling, ik_iterations
                )
        self.accepted[env_ids] = ok

    def _place(self, env, env_ids, robot_ik_cfg, grasp_offset, touch_theta, gripper_coupling, ik_iterations):
        ids = self._seed_arm(env, env_ids)
        n = len(ids)
        grasp_pos, _ = grasp_offset.apply(self.rod)
        pos = grasp_pos[ids]
        rod_q = wp.to_torch(self.rod.data.root_link_quat_w)[ids]
        basis = mu.matrix_from_quat(rod_q)
        approach, closing = -basis[:, :, 2], basis[:, :, 1]
        theta = torch.full((n,), touch_theta, device=env.device)
        # Of the two physically identical grips, choose the one closer to the seed
        # in SO(3); this limits wrist travel without narrowing the sampled rod yaw.
        robot_q = wp.to_torch(self.robot.data.body_link_quat_w)[ids]
        flange_to_tcp = mu.quat_mul(mu.quat_inv(robot_q[:, self.base_id]), robot_q[:, self.ee_id])
        across = torch.cross(approach, closing, dim=1)
        q = mu.quat_from_matrix(torch.stack((approach, closing, across), dim=2))
        flipped_q = mu.quat_from_matrix(torch.stack((approach, -closing, -across), dim=2))
        seed = robot_q[:, self.base_id]
        flip = (flipped_q * seed).sum(1).abs() > (q * seed).sum(1).abs()
        target = mu.quat_mul(torch.where(flip[:, None], flipped_q, q), flange_to_tcp)
        self._solve_ik(ids, pos, target, ik_iterations)
        grasp_held_asset(env, ids, robot_ik_cfg, gripper_coupling, theta=theta)
        return _ik_reached(self.robot, self.joint_ids, self.ee_id, ids, pos, target)

    def _rod_in_hand(self, ids):
        return mu.subtract_frame_transforms(
            wp.to_torch(self.robot.data.body_link_pos_w)[ids, self.ee_id],
            wp.to_torch(self.robot.data.body_link_quat_w)[ids, self.ee_id],
            wp.to_torch(self.rod.data.root_link_pos_w)[ids],
            wp.to_torch(self.rod.data.root_link_quat_w)[ids],
        )

    def _settle_face_rest(self, env, ids, reset_assets):
        """Settle the rod and closing fingers for 200 ms with the arm held at its solved pose."""
        all_ids = torch.arange(env.num_envs, device=env.device)
        snapshot = get_reset_state(env, all_ids, reset_assets, is_relative=True)
        sources = ids[torch.randint(len(ids), (env.num_envs,), device=env.device)]
        sources[ids] = ids
        targets = [wp.to_torch(getattr(self.robot.data, f"joint_{key}_target")).clone()
                   for key in ("pos", "vel", "effort")]
        close = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        close[:, -1] = -1
        try:
            set_reset_state(env, snapshot[sources], all_ids, reset_assets, is_relative=True)
            env.sim.forward()
            # Precollection runs inside the reset event, before normal episode
            # controller initialization. Hold the solved arm against gravity
            # while the rod and coupled fingers move freely.
            q_start = wp.to_torch(self.robot.data.joint_pos).clone()
            self.robot.set_joint_position_target(q_start)
            self.robot.set_joint_velocity_target(torch.zeros_like(q_start))
            self.robot.set_joint_effort_target(torch.zeros_like(q_start))
            arm_start = q_start[:, self.joint_ids]
            arm_still = torch.zeros_like(arm_start)
            env.action_manager.reset(all_ids)
            grasp_p, grasp_q = self._rod_in_hand(ids)
            for _ in range(max(1, round(0.20 / env.step_dt))):
                env.action_manager.process_action(close)
                for _ in range(env.cfg.decimation):
                    self.robot.write_joint_position_to_sim(position=arm_start, joint_ids=self.joint_ids)
                    self.robot.write_joint_velocity_to_sim(velocity=arm_still, joint_ids=self.joint_ids)
                    env.action_manager.apply_action()
                    env.scene.write_data_to_sim()
                    env.sim.step(render=False)
                    env.scene.update(dt=env.physics_dt)
            pose = wp.to_torch(self.rod.data.root_link_state_w)[ids, :7].clone()
            board = env.scene["nistboard"]
            root, quat = mu.subtract_frame_transforms(
                wp.to_torch(board.data.root_link_pos_w)[ids], wp.to_torch(board.data.root_link_quat_w)[ids],
                pose[:, :3], pose[:, 3:],
            )
            lift, ok = clear_rest_pose(root, mu.matrix_from_quat(quat))
            board_q = wp.to_torch(board.data.root_link_quat_w)[ids]
            pose[:, :3] += lift[:, None] * mu.matrix_from_quat(board_q)[:, :, 2]
            final_p, final_q = self._rod_in_hand(ids)
            ok &= (final_p - grasp_p).norm(dim=1) <= 0.001
            ok &= mu.quat_error_magnitude(final_q, grasp_q) <= math.radians(2)
        finally:
            finite = torch.isfinite(wp.to_torch(self.rod.data.root_state_w)).all(dim=1)
            finite &= torch.isfinite(wp.to_torch(self.robot.data.joint_pos)).all(dim=1)
            if not finite.all():
                clear_solver(env, ~finite)
            set_reset_state(env, snapshot, all_ids, reset_assets, is_relative=True)
            self.robot.set_joint_position_target(targets[0])
            self.robot.set_joint_velocity_target(targets[1])
            self.robot.set_joint_effort_target(targets[2])
            env.scene.write_data_to_sim()
            env.action_manager.reset(all_ids)
        if ok.any():
            self.rod.write_root_pose_to_sim(pose[ok], env_ids=ids[ok])
            self.rod.write_root_velocity_to_sim(torch.zeros_like(pose[ok, :6]), env_ids=ids[ok])
        return ok


class pickup_on_flats(reset_ee_pose_for_pickup):
    """Use the rectangular pickup sampler on the single pair of flats of a lying round rod."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ee_id = self.robot.find_bodies(cfg.params["robot_ik_cfg"].body_names)[0][0]
        self.ik_solved = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.pickup_landings = torch.zeros(4, dtype=torch.long, device=env.device)

    def _pickup_geometry(self, env, env_ids, keypoints, keypoint_for_down_axis, max_flat_tilt, rest_half_size):
        rod = self.held
        root = wp.to_torch(rod.data.root_link_pos_w)[env_ids]
        basis = mu.matrix_from_quat(wp.to_torch(rod.data.root_link_quat_w)[env_ids])
        table_z = wp.to_torch(env.scene["ur5_metal_support"].data.root_link_pos_w)[env_ids, 2]
        board = env.scene["nistboard"]
        root_b = mu.quat_apply_inverse(
            wp.to_torch(board.data.root_link_quat_w)[env_ids], root - wp.to_torch(board.data.root_link_pos_w)[env_ids]
        )
        # Count actual settled drops before requiring the whole footprint to clear the board.
        height = root[:, 2] - table_z
        settled = (height > -0.01) & (height < 0.10)
        on_top = (root_b[:, :2].abs().amax(dim=1) <= BOARD_HALF_WIDTH) & (root_b[:, 2] > 0)
        edge_distance = (root_b[:, :2].abs() - BOARD_HALF_WIDTH).clamp_min(0).norm(dim=1)
        clear = edge_distance > 0.029
        self.pickup_landings += torch.stack((
            env_ids.new_tensor(len(env_ids)), settled.sum(), (settled & on_top).sum(), (settled & ~clear).sum(),
        ))
        # A round shaft can rest at an oblique roll. Its pad normal must have a horizontal projection.
        flat = (basis[:, 2, 2].abs() < math.sin(max_flat_tilt)) & (basis[:, :2, 1].norm(dim=1) > 0.1)
        flat &= (height.abs() < 0.017) & clear
        grasp_pos, _ = keypoints[0][0].apply(rod)
        self.ik_solved[env_ids] = False
        return flat, torch.zeros_like(env_ids), grasp_pos[env_ids, 2] - table_z

    def _solve_ik(self, env_ids, pos_w, quat_w, ik_iterations):
        super()._solve_ik(env_ids, pos_w, quat_w, ik_iterations)
        self.ik_solved[env_ids] = _ik_reached(
            self.robot, self.joint_ids, self.ee_id, env_ids, pos_w, quat_w,
            self.cfg.params["max_hand_error"], self.cfg.params["max_hand_turn"],
        )

    def _hold(self, env, env_ids, run, reset_assets, seconds):
        return super()._hold(env, env_ids, run & self.ik_solved[env_ids], reset_assets, seconds)


def valid_flat_grasp(env, env_ids):
    chooser = env.event_manager.get_term_cfg("reset_positioning").func.cfg.params["reset_term"].func
    valid = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
    for index, name in enumerate(chooser.names):
        mine = chooser.term_samples[env_ids] == index
        valid |= mine & chooser.strategies[name][-1].func.accepted[env_ids]
    return valid


class keyed_peg_reset_accumulator(reset_accumulator):
    """Audit full-angle coverage before the balanced collector truncates family quotas."""

    def _precollect(self, env, reset_term):
        bins = 12
        hist = torch.zeros(len(self.names), bins, 3, dtype=torch.long, device=env.device)
        chooser = reset_term.func
        steps = [chooser.strategies[name][-1].func for name in self.names]
        batches = 0
        rejections = {}

        def record(env, tags, valid, rejected):
            nonlocal batches
            batches += 1
            rejections.update(rejected)
            rod = wp.to_torch(env.scene["rod"].data.root_link_quat_w)
            board = wp.to_torch(env.scene["nistboard"].data.root_link_quat_w)
            axis = mu.matrix_from_quat(mu.quat_mul(mu.quat_inv(board), rod))[:, :, 0]
            heading = torch.atan2(axis[:, 1], axis[:, 0])
            angle_bin = ((heading + math.pi) * (bins / (2 * math.pi))).long().clamp(0, bins - 1)
            cells = tags * bins + angle_bin
            solved = torch.stack([step.ik_solved for step in steps]).gather(0, tags[None]).squeeze(0)
            masks = (torch.ones_like(valid), solved, valid)
            for i, mask in enumerate(masks):
                hist[:, :, i] += torch.bincount(cells[mask], minlength=len(self.names) * bins).view(-1, bins)

            if batches in (1, 3) or batches % 25 == 0:
                stats = {
                    "drawn_IK_valid": dict(zip(self.names, hist.sum(dim=1).tolist())),
                    "rejected_by_condition": {
                        name: dict(zip(self.names, values.tolist())) for name, values in rejections.items()
                    },
                }
                print(f"RESET_CANDIDATES_BATCH {batches} {json.dumps(stats)}", flush=True)

        try:
            super()._precollect(env, reset_term, record_candidates=record)
        finally:
            counts = hist.cpu().tolist()
            self.precollect_counts = {
                name: {
                    "drawn": sum(row[0] for row in counts[i]),
                    "ik_solved": sum(row[1] for row in counts[i]),
                    "valid": sum(row[2] for row in counts[i]),
                    "by_yaw_deg": counts[i],
                }
                for i, name in enumerate(self.names)
            }
            report = {
                "edges_deg": list(range(-180, 181, 30)),
                "columns": ["drawn", "ik_solved", "valid_before_quota"],
                "families": self.precollect_counts,
                "rejected_by_condition": {
                    name: dict(zip(self.names, values.tolist())) for name, values in rejections.items()
                },
            }
            pickup = steps[self.names.index("start_pickup")]
            if hasattr(pickup, "pickup_landings"):
                report["pickup_landings"] = dict(zip(
                    ("dropped", "settled", "on_board", "possible_footprint_overlap"), pickup.pickup_landings.tolist()
                ))
            print(f"RESET_CANDIDATES {json.dumps(report)}", flush=True)
            if self.precollect_save_path:
                Path(self.precollect_save_path + ".candidates.json").write_text(json.dumps(report, indent=2) + "\n")
