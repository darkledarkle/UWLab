# SPDX-License-Identifier: BSD-3-Clause
"""Check sampled poses against the physical tip, flats and rotating board frame."""

import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from isaaclab.utils import math as mu

from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import KEYED_PEG, KEYED_PEG_BOARD
from uwlab_tasks.manager_based.manipulation.nist.env_cfg import GRASPED_HOVER_POSE_RANGE
from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import KEYED_BORE_RADIUS
from uwlab_tasks.manager_based.manipulation.nist.mdp.keyed_peg_resets import (
    BOARD_HALF_WIDTH, REST_ANGLE_MARGIN, SLOT_WINDOW, clear_rest_pose, drop_beside_board, place_at_slot, rest_pose_valid,
)


@pytest.mark.parametrize("on_board", [True, False])
def test_slot_pose_uses_the_board_frame_and_the_correct_point_on_the_rod(on_board):
    n = 512
    held = KEYED_PEG.copy()  # offsets cache tensors per config instance
    ids = torch.arange(n)
    pos = torch.randn(n, 3)
    yaw = torch.linspace(-math.pi, math.pi, n)
    q = mu.quat_from_euler_xyz(torch.zeros(n), torch.zeros(n), yaw)
    board = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=wp.from_torch(pos), root_link_quat_w=wp.from_torch(q)))
    saved = torch.empty(n, 7)
    rod = SimpleNamespace(
        write_root_pose_to_sim=lambda pose, env_ids: saved.index_copy_(0, env_ids, pose),
        write_root_velocity_to_sim=lambda *a, **k: None,
    )
    env = SimpleNamespace(device="cpu", scene={"nistboard": board, "rod": rod})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(510)
        place_at_slot(env, ids, on_board, GRASPED_HOVER_POSE_RANGE, KEYED_PEG_BOARD.assembled_offset.pos[2],
                      held.grasp_offset)
    root, rot = mu.subtract_frame_transforms(pos, q, saved[:, :3], saved[:, 3:])
    key = mu.matrix_from_quat(rot)[:, :, 0]
    angle = torch.atan2(key[:, 1], key[:, 0])
    assert angle.min() < -3.1 and angle.max() > 3.1
    if on_board:
        tip, _ = held.assembled_offset.combine(root, rot)
        torch.testing.assert_close(tip, torch.tensor([0., 0., -0.006]).expand(n, 3))
        assert angle.abs().min() > SLOT_WINDOW + REST_ANGLE_MARGIN
    else:
        tcp, _ = held.grasp_offset.combine(root, rot)
        tcp[:, 2] -= KEYED_PEG_BOARD.assembled_offset.pos[2]
        tcp = mu.quat_apply(q, tcp)  # jitter around each world-space seat
        for i, axis in enumerate(("x", "y", "z")):
            lo, hi = GRASPED_HOVER_POSE_RANGE[axis]
            assert lo <= tcp[:, i].min() < lo + 0.0005
            assert hi - 0.0005 < tcp[:, i].max() <= hi
        assert key[:, 2].abs().max() <= math.sin(0.3)

def test_geometric_rest_rejects_outside_bore_wrong_depth_and_headings_in_the_margin():
    theta = torch.tensor([math.pi, -1., -2., 1., SLOT_WINDOW + REST_ANGLE_MARGIN / 2])
    key = torch.stack((theta.cos(), theta.sin(), torch.zeros_like(theta)), dim=1)
    clearance = KEYED_BORE_RADIUS - 0.008
    tip = torch.tensor([[0, 0, -0.0062], [0, 0, -0.00574], [0, 0, -0.00626],
                        [0, clearance + 0.00001, -0.006], [0, 0, -0.006]])
    assert rest_pose_valid(tip, key).tolist() == [True, False, False, False, False]


def test_pickup_drops_clear_rotated_board_and_mat_edges():
    from isaaclab.managers import SceneEntityCfg
    from uwlab_tasks.manager_based.manipulation.nist.keyed_peg_env_cfg import _KEYED_BOARD_RANGE
    from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_env_cfg import PICKUP_DROP_RANGE

    n = 800
    ids = torch.arange(n)
    # Exercise all centre and yaw extrema as they occur in the task.
    extremes = torch.cartesian_prod(*[torch.tensor(_KEYED_BOARD_RANGE[k]) for k in ("x", "y", "yaw")])
    x, y, yaw = extremes.repeat(n // 8, 1).T
    board_p = torch.stack((x, y, torch.full_like(x, .017)), dim=1)
    zero = torch.zeros_like(x)
    board_q = mu.quat_from_euler_xyz(zero, zero, yaw)
    support_p = torch.stack((zero, zero, torch.full_like(x, -.013)), dim=1)
    saved = torch.empty(n, 7)
    rod = SimpleNamespace(
        write_root_pose_to_sim=lambda pose, env_ids: saved.index_copy_(0, env_ids, pose),
        write_root_velocity_to_sim=lambda *a, **k: None,
    )
    env = SimpleNamespace(device="cpu", scene={
        "rod": rod, "nistboard": SimpleNamespace(data=SimpleNamespace(root_pos_w=wp.from_torch(board_p))),
        "ur5_metal_support": SimpleNamespace(data=SimpleNamespace(root_pos_w=wp.from_torch(support_p))),
    })
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(511)
        drop_beside_board(env, ids, SceneEntityCfg("rod"), SceneEntityCfg("ur5_metal_support"),
                          PICKUP_DROP_RANGE, SceneEntityCfg("nistboard"), KEYED_PEG.bottom_offset.pos[2])
    tip, _ = KEYED_PEG.copy().bottom_offset.combine(saved[:, :3], saved[:, 3:])
    tip_z = tip[:, 2] - support_p[:, 2]
    lo, hi = PICKUP_DROP_RANGE["z"]
    assert lo <= tip_z.min() < lo + 0.0005 and hi - 0.0005 < tip_z.max() <= hi
    # The equality must survive rolls in either direction, including overturned rods.
    assert (tip[:, 2] - saved[:, 2]).min() < -0.025 and (tip[:, 2] - saved[:, 2]).max() > 0.025
    local = mu.quat_apply_inverse(board_q, saved[:, :3] - board_p)
    radius = 0.029  # circumscribes the 52 mm rod, including key
    assert (local[:, :2].abs().amax(dim=1) > BOARD_HALF_WIDTH + radius).all()
    # Bounding rectangle of the mat's top surface in the scene frame.
    mat_lo = torch.tensor([-.2753, -.5395])
    mat_hi = torch.tensor([1.0746, .2704])
    assert (saved[:, :2] - radius > mat_lo).all() and (saved[:, :2] + radius < mat_hi).all()
    assert (saved[:, 0] < x).any() and (saved[:, 0] > x).any()
    half_extent = BOARD_HALF_WIDTH * (yaw.sin().abs() + yaw.cos().abs())
    assert (board_p[:, :2] - half_extent[:, None] > mat_lo).all()
    assert (board_p[:, :2] + half_extent[:, None] < mat_hi).all()

def test_key_projection_clears_all_corners_and_checks_the_immersed_shaft():
    tilt = torch.tensor([0.01, -0.01, 0., 0.], dtype=torch.float64)
    basis = mu.matrix_from_quat(mu.quat_from_euler_xyz(
        torch.zeros_like(tilt), tilt, torch.full_like(tilt, math.pi / 2)
    ))
    root = torch.tensor([[0., 0., .020], [0., 0., .020], [0., 0., .0201], [0., 0., .020]], dtype=tilt.dtype)
    # Put the tip well within the bore for the tilted poses. The fourth shaft
    # would fit a circular bore but extends outside the inscribed polygon.
    root[:, :2] += .026 * basis[:, :2, 2]
    root[3, 0] = KEYED_BORE_RADIUS - .008 - .0000001
    lift, ok = clear_rest_pose(root, basis)
    assert ok.tolist() == [True, True, True, False]
    assert lift[0] > 0 and lift[1] == 0 and lift[2] == 0
    corners = torch.cartesian_prod(
        tilt.new_tensor([math.sqrt(.008 ** 2 - .0025 ** 2), .012]), tilt.new_tensor([-.0025, .0025]),
        tilt.new_tensor([-.020, 0.]),
    )
    lowest = root[:, 2] + lift + (basis[:, 2, :] @ corners.T).amin(1)
    assert lowest.min() >= 2e-6 - 1e-12
    assert lowest[0].item() == pytest.approx(2e-6, abs=1e-12)


def test_pickup_uses_the_flat_grasp_height_of_the_settled_rod():
    from uwlab_tasks.manager_based.manipulation.nist.mdp.keyed_peg_resets import pickup_on_flats

    # Two lying rods beside the board, a lying rod on its edge, and one upright rod.
    ids = torch.arange(4)
    root = torch.tensor([[.14, 0., .008], [-.14, 0., .008], [.085, 0., .008], [.14, 0., .026]])
    pitch = torch.deg2rad(torch.tensor([85., 95., 90., 0.]))
    quat = mu.quat_from_euler_xyz(torch.zeros(4), pitch, torch.zeros(4))

    def asset(pos, rot):
        return SimpleNamespace(data=SimpleNamespace(
            root_pos_w=wp.from_torch(pos), root_quat_w=wp.from_torch(rot),
            root_link_pos_w=wp.from_torch(pos), root_link_quat_w=wp.from_torch(rot),
        ))

    rod = asset(root, quat)
    support = asset(torch.zeros_like(root), torch.tensor([[0., 0., 0., 1.]]).repeat(4, 1))
    env = SimpleNamespace(scene={"nistboard": support, "ur5_metal_support": support})
    step = SimpleNamespace(held=rod, ik_solved=torch.ones(4, dtype=torch.bool), pickup_landings=torch.zeros(4))
    geom = KEYED_PEG.copy()
    valid, choice, height = pickup_on_flats._pickup_geometry(
        step, env, ids, [(geom.grasp_offset, geom.grasp_touch_theta_newton)], (0, 0), math.radians(10), (.008, .008)
    )
    assert valid.tolist() == [True, True, False, False]
    assert choice.tolist() == [0] * 4
    torch.testing.assert_close(height, root[:, 2] + .0185 * torch.cos(pitch))
    assert step.pickup_landings.tolist() == [4, 4, 0, 1]
