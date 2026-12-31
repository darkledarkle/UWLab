# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU tests for keyed peg geometry, contact timing and rod-axis turn measurement."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp
from pxr import Usd, UsdGeom

from uwlab_tasks.manager_based.manipulation.assembly_symmetry import apply, mul
from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import (
    KEYED_BORE_RADIUS, KEYED_MOUTH_CHAMFER, KEYED_PEG, KEYED_PEG_BOARD, KEYED_SLOT_HALF_WIDTH, KEYED_SLOT_REACH, PLAIN_PEG,
)
from uwlab_tasks.manager_based.manipulation.nist.factory_profiles import KEYED_PEG_PROFILE
from uwlab_tasks.manager_based.manipulation.nist.mdp.keyed_peg import (
    RodTurnHistory,
    _rod_board_contact,
    key_fits_slot,
    keyed_peg_progress,
)
from uwlab_tasks.manager_based.manipulation.nist.mdp.task import _assembled_metrics_from_root_poses


def _rotation(axis, degrees):
    radians = torch.deg2rad(torch.as_tensor(degrees, dtype=torch.float32).reshape(-1))
    q = torch.zeros(len(radians), 4)
    q[:, axis] = torch.sin(radians / 2)
    q[:, 3] = torch.cos(radians / 2)
    return q


def test_seat_metrics_measure_tip_and_assembly_symmetry():
    board_pos = torch.tensor([[0.44, -0.1, 0.05]]).expand(4, -1)
    board_q = _rotation(2, [60] * 4)
    relative = torch.cat((_rotation(2, [0, 180, 90]), _rotation(0, [180])))
    rod_q = mul(board_q, relative)
    # Tip at the seat for each orientation, including upside-down.
    tip_object = torch.tensor([[0.0, 0.0, -0.026]]).expand(4, -1)
    root = board_pos + torch.tensor([0.0, 0.0, -0.028]) - apply(rod_q, tip_object)
    for geom, expected in ((KEYED_PEG, [0, 180, 90, 180]), (PLAIN_PEG, [0, 0, 0, 180])):
        angle, xy, z = _assembled_metrics_from_root_poses(root, rod_q, board_pos, board_q, geom, KEYED_PEG_BOARD)
        torch.testing.assert_close(torch.rad2deg(angle), torch.tensor(expected).float(), atol=2e-5, rtol=1e-5)
        assert xy.max() < 1e-7 and z.abs().max() < 1e-7


def test_success_and_touchdown_dimensions_match_generated_aperture():
    assets = Path(__file__).resolve().parents[3] / "uwlab_assets/data/Props/NIST/KeyedPeg"
    stage = Usd.Stage.Open(str(assets / "board_keyed.usda"))
    points = np.array(UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/collisions/solid")).GetPointsAttr().Get())
    # The ring where the chamfer meets the parallel walls has no board exterior vertices.
    ring = points[np.isclose(points[:, 2], -KEYED_MOUTH_CHAMFER)]
    slot_end = ring[np.isclose(ring[:, 0], ring[:, 0].max())]
    np.testing.assert_allclose(
        [-ring[:, 0].min(), ring[:, 0].max(), np.abs(slot_end[:, 1]).max()],
        [KEYED_BORE_RADIUS, KEYED_SLOT_REACH, KEYED_SLOT_HALF_WIDTH], atol=1e-7,
    )


def test_key_must_fit_slot_side_and_end_walls():
    q = _rotation(2, [0, 180, 0, 1.4, 0, 0])
    root = torch.zeros(6, 3)
    side_clearance = KEYED_SLOT_HALF_WIDTH - 0.0025
    root[2, 1] = side_clearance + 1e-5
    root[3, 1] = side_clearance - 0.0001  # small translation and acceptable yaw together exceed slot width
    root[4, 0] = KEYED_SLOT_REACH - 0.012 + 1e-5
    root[5, 1] = side_clearance - 1e-5
    assert key_fits_slot(root, q).tolist() == [True, False, False, False, False, True]


def test_seated_and_withdrawn_profile_keeps_one_alignment():
    profile = KEYED_PEG_PROFILE.class_type(KEYED_PEG_PROFILE)
    for fraction, expected_z in ((0.05, -0.02789), (0.7, 0.), (1.1, 0.0035), (1.5, 0.006)):
        pos, quat = profile.sample((fraction, fraction), 16, "cpu")
        torch.testing.assert_close(pos, torch.tensor([0, 0, expected_z]).expand(16, -1))
        torch.testing.assert_close(quat, _rotation(2, [0] * 16))


def test_touchdown_path_reversals_quaternion_sign_and_partial_reset():
    hist = RodTurnHistory(2, "cpu")
    no_contact = torch.tensor([False, False])
    hist.update(_rotation(2, [10, 0]), no_contact)
    hist.update(_rotation(2, [170, 0]), torch.tensor([True, False]))
    hist.update(-_rotation(2, [-170, 70]), no_contact)
    hist.update(_rotation(2, [160, 90]), torch.tensor([True, True]))
    torch.testing.assert_close(torch.rad2deg(hist.net), torch.tensor([-10.0, 0.0]))
    torch.testing.assert_close(torch.rad2deg(hist.path), torch.tensor([50.0, 0.0]))
    torch.testing.assert_close(torch.rad2deg(hist.angle_at_touch), torch.tensor([170.0, 90.0]))
    assert hist.steps.tolist() == [2, 0]
    hist.reset(torch.tensor([0]))
    hist.update(_rotation(2, [70, 100]), no_contact)
    assert hist.steps.tolist() == [0, 1] and hist.touched.tolist() == [False, True]
    torch.testing.assert_close(torch.rad2deg(hist.net), torch.tensor([0.0, 10.0]))


def test_tilting_is_not_axial_twist():
    hist = RodTurnHistory(1, "cpu")
    contact = torch.tensor([True])
    q = _rotation(2, 80)
    hist.update(q, contact)
    q = mul(q, _rotation(1, 35))
    hist.update(q, contact)
    hist.update(mul(q, _rotation(2, 26)), contact)
    torch.testing.assert_close(hist.path, torch.tensor([math.radians(26)]))


def test_touchdown_counts_only_active_rod_board_contact():
    args = [
        wp.array([4], dtype=int, device="cpu"),
        wp.array([[0, 1], [1, 2], [2, 1], [2, 1], [1, 2]], dtype=wp.vec2i, device="cpu"),
        wp.array([-0.1, 0.02, 0.0, -0.01, -0.1], dtype=float, device="cpu"),
        wp.array([0, 1, 2, 3, 4], dtype=int, device="cpu"),
        wp.array([0, 1, 2], dtype=int, device="cpu"),
    ]
    touching = wp.zeros(5, dtype=int, device="cpu")
    wp.launch(_rod_board_contact, dim=5, inputs=[*args, touching], device="cpu")
    assert touching.numpy().tolist() == [0, 0, 1, 1, 0]


def test_metrics_log_conditional_completed_episode_means():
    term = object.__new__(keyed_peg_progress)
    term._env = SimpleNamespace(extras={})
    term.history = RodTurnHistory(3, "cpu")
    term.history.update(_rotation(2, [40, 70, 0]), torch.tensor([True, True, False]))
    term.history.update(_rotation(2, [10, 20, 20]), torch.tensor([False, False, False]))
    term.plain = False
    term.is_success = torch.tensor([True, False, True])
    term.totals = torch.zeros(6, dtype=torch.float64)
    term.reset()
    logs = term._env.extras["log"]
    assert logs["Insertion/touchdown_count"] == 2
    assert logs["Insertion/touchdown_success_count"] == 1
    for name, expected in (("success_axial_path_deg", 30), ("success_axial_net_deg", -30),
                           ("touchdown_key_error_deg", 55), ("success_steps_from_touchdown", 1)):
        torch.testing.assert_close(logs[f"Insertion/{name}"].float(), torch.tensor(float(expected)))
    term.reset()
    assert logs["Insertion/touchdown_count"] == 2
    assert not term.history.touched.any()
