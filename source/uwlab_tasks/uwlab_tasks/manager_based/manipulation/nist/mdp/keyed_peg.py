# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Touchdown and rod twist measured at policy ticks in the keyed insertion task."""

import torch

import warp as wp

from ...assembly_symmetry import apply, inv, mul
from ..assembly_keypoints import (
    KEYED_BORE_RADIUS, KEYED_MOUTH_CHAMFER, KEYED_PEG, KEYED_PEG_BOARD, KEYED_SLOT_HALF_WIDTH, KEYED_SLOT_REACH,
)
from .terminations import progress_context


@wp.kernel
def _rod_board_contact(
    count: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i),
    distances: wp.array(dtype=float),
    worlds: wp.array(dtype=int),
    tags: wp.array(dtype=int),
    touching: wp.array(dtype=int),
):
    i = wp.tid()
    if i < count[0] and distances[i] <= 0.0:
        a, b = geoms[i][0], geoms[i][1]
        if a >= 0 and b >= 0 and tags[a] * tags[b] == 2:
            wp.atomic_max(touching, worlds[i], 1)


def key_fits_slot(root_in_board, rod_in_board):
    """Check both ends of the protruding key against the slot end and side walls.

    The four outer corners are at rod x=12 mm, y=±2.5 mm and z=-20 or 0 mm.
    Their maximum x and absolute y can be evaluated as extents along the board axes.
    """
    x, y, z, w = rod_in_board.unbind(-1)
    xx = 1 - 2 * (y.square() + z.square())
    xy = 2 * (x * y - z * w)
    xz = 2 * (x * z + y * w)
    yx = 2 * (x * y + z * w)
    yy = 1 - 2 * (x.square() + z.square())
    yz = 2 * (y * z - x * w)
    center_x = root_in_board[:, 0] + 0.012 * xx - 0.010 * xz
    center_y = root_in_board[:, 1] + 0.012 * yx - 0.010 * yz
    max_x = center_x + 0.0025 * xy.abs() + 0.010 * xz.abs()
    max_abs_y = center_y.abs() + 0.0025 * yy.abs() + 0.010 * yz.abs()
    return (center_x > 0) & (max_x <= KEYED_SLOT_REACH) & (max_abs_y <= KEYED_SLOT_HALF_WIDTH)


class RodTurnHistory:
    """Per-episode first contact and twist of the rod relative to the board."""

    def __init__(self, n, device):
        self.previous = torch.zeros(n, 4, device=device)
        self.previous[:, 3] = 1
        self.touched = torch.zeros(n, dtype=torch.bool, device=device)
        self.steps = torch.zeros(n, dtype=torch.long, device=device)
        self.net = torch.zeros(n, device=device)
        self.path = torch.zeros_like(self.net)
        self.angle_at_touch = torch.zeros_like(self.net)

    def update(self, relative_quat, contact_in_hole):
        # Swing-twist decomposition of the incremental rotation in the previous rod frame.
        # Project onto local +Z and take the signed shortest twist, independent of q's sign.
        delta = mul(inv(self.previous), relative_quat)
        delta = torch.where(delta[:, 3:] < 0, -delta, delta)
        twist = 2 * torch.atan2(delta[:, 2], delta[:, 3])
        twist = torch.where(self.touched, twist, 0.0)
        self.net += twist
        self.path += twist.abs()
        self.steps += self.touched.long()
        self.previous.copy_(relative_quat)

        # The key points along rod +X and the slot along board +X. Project onto the board face.
        x, y, z, w = relative_quat.unbind(-1)
        heading = torch.atan2(2 * (x * y + z * w), 1 - 2 * (y.square() + z.square()))
        first = contact_in_hole & ~self.touched
        self.angle_at_touch.copy_(torch.where(first, heading.abs(), self.angle_at_touch))
        self.touched |= contact_in_hole

    def reset(self, ids):
        self.previous[ids] = 0
        self.previous[ids, 3] = 1
        self.touched[ids] = False
        self.steps[ids] = 0
        self.net[ids] = 0
        self.path[ids] = 0
        self.angle_at_touch[ids] = 0


class keyed_peg_progress(progress_context):
    """Cache the success gate and measure the interval from first tip-in-hole contact to success.

    A contact is a nonpositive signed rod/board distance at the last solver substep of a policy
    tick, with the tip centre inside the chamfered mouth and below the board face. The first such
    tick has elapsed time zero. All later turns count, including time spent backing out.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.history = RodTurnHistory(env.num_envs, env.device)
        solver = env.sim.backend_manager.backend.solver
        self.contact_data = solver.mjw_data
        # Resolve collider owners once, using this model's actual MuJoCo body and geom names.
        names = [env.scene[key].cfg.prim_path.split("/")[-1].lower() for key in ("rod", "nistboard")]
        model = solver.mj_model
        tags = []
        for i, body in enumerate(model.geom_bodyid):
            name = f"{model.body(body).name}/{model.geom(i).name}".lower()
            tags.append(next((tag for tag, part in enumerate(names, 1) if part in name), 0))
        if 1 not in tags or 2 not in tags:
            raise ValueError(f"Cannot find rod and board collision geometries for {names}")
        self.geom_tags = wp.array(tags, dtype=int, device=env.device)
        self.touching = wp.zeros(env.num_envs, dtype=int, device=env.device)
        self.totals = torch.zeros(6, device=env.device, dtype=torch.float64)
        self.plain = cfg.params["held_geom"].symmetry_id == "nist_plain_peg"

    def __call__(
        self, env, orient_thresh=0.025, xy_thresh=0.0025, z_thresh=0.001, z_min=None,
        held_geom=KEYED_PEG, fixed_geom=KEYED_PEG_BOARD, held_key="rod", fixed_key="nistboard",
    ):
        never = super().__call__(env, orient_thresh, xy_thresh, z_thresh, z_min, held_geom, fixed_geom,
                                 held_key, fixed_key)
        board = wp.to_torch(env.scene[fixed_key].data.root_quat_w)
        rod = wp.to_torch(env.scene[held_key].data.root_quat_w)
        relative_quat = mul(inv(board), rod)
        if not self.plain:
            rod_pos = wp.to_torch(env.scene[held_key].data.root_pos_w)
            board_pos = wp.to_torch(env.scene[fixed_key].data.root_pos_w)
            self.is_success &= key_fits_slot(apply(inv(board), rod_pos - board_pos), relative_quat)
        data = self.contact_data
        c = data.contact
        self.touching.zero_()
        wp.launch(_rod_board_contact, dim=c.geom.shape[0],
                  inputs=[data.nacon, c.geom, c.dist, c.worldid, self.geom_tags, self.touching],
                  device=self.touching.device)
        # Both symmetry groups measure displacement at the rod tip. At z_distance=0 the tip
        # is at the CAD seat, 28 mm below the face. The chamfer widens the mouth by 0.4 mm.
        in_hole = (self.xy_distance < KEYED_BORE_RADIUS + KEYED_MOUTH_CHAMFER) & (self.z_distance <= -fixed_geom.assembled_offset.pos[2])
        self.history.update(relative_quat, in_hole & wp.to_torch(self.touching).bool())
        return never

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        h = self.history
        touch = h.touched[ids]
        success = self.is_success[ids] & touch
        # Keep counts with cumulative means so batches containing no touchdown/success neither
        # introduce zeros into those estimates nor produce a NaN in the training logger.
        self.totals += torch.stack((
            touch.sum(), success.sum(), torch.where(touch, h.angle_at_touch[ids], 0).sum(),
            torch.where(success, h.path[ids], 0).sum(), torch.where(success, h.net[ids], 0).sum(),
            torch.where(success, h.steps[ids], 0).sum(),
        )).double()
        touches, successes, angle, path, net, steps = self.totals.unbind()
        logs = self._env.extras.setdefault("log", {})
        logs.update({
            "Insertion/touchdown_count": touches.clone(),
            "Insertion/touchdown_success_count": successes.clone(),
            "Insertion/success_axial_path_deg": torch.rad2deg(path / successes.clamp_min(1)),
            "Insertion/success_axial_net_deg": torch.rad2deg(net / successes.clamp_min(1)),
            "Insertion/success_steps_from_touchdown": steps / successes.clamp_min(1),
        })
        key = "rod_heading" if self.plain else "key_error"
        logs[f"Insertion/touchdown_{key}_deg"] = torch.rad2deg(angle / touches.clamp_min(1))
        h.reset(ids)
        self.is_success[ids] = False
