# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GPU checks of the ray-depth observation of the POMDP Ray task.

Run through the GPU claim: ``gpu-claim python -m pytest -q <this file>`` (uses ``UWLAB_TEST_DEVICE`` or ``cuda:0``).
The environment also carries unjittered 128 px copies of both cameras, the RGB task's image size, to compare against.
"""

import gymnasium as gym
import os
import torch

import pytest
from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import parse_env_cfg

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.nist.rectangular_peg_pomdp_ray_env_cfg import (
    MAX_DEPTH,
    RAY_GRID,
    RAY_IMAGE_SIZE,
    RAYS_PER_PATCH,
)

TASK = "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-Ray-v0"
NUM_ENVS = 4
FULL_SIZE = 128
CAMERAS = ("side_camera", "wrist_camera")
FINGER_REACH = 0.25  # [m] the wrist camera sees the table and the board farther than this; only the hand is closer


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """Ray observation, its 32 px depth images and the 128 px depth images of the same cameras after a few steps."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    tmp_path = tmp_path_factory.mktemp("ray_depth")
    device = os.environ.get("UWLAB_TEST_DEVICE", "cuda:0")
    cfg = parse_env_cfg(TASK, device=device, num_envs=NUM_ENVS)
    params = cfg.events.reset_positioning.params
    params["buffer_size"] = 32
    params["precollect_save_path"] = str(tmp_path / "reset_bank.pt")
    cfg.physics_evidence_dir = str(tmp_path / "physics")
    for name in CAMERAS:
        camera = getattr(cfg.scene, name)
        full = camera.replace(
            prim_path=camera.prim_path.replace(name.replace("_camera", ""), "full_" + name.replace("_camera", "")),
            height=FULL_SIZE,
            width=FULL_SIZE,
        )
        full.spawn = camera.spawn.copy()
        setattr(cfg.scene, "full_" + name, full)
        setattr(cfg.events, f"randomize_{name}_mount", None)  # same pose for both sizes
    with launch_simulation(cfg, {}):
        env = gym.make(TASK, cfg=cfg)
        try:
            obs, _ = env.reset()
            action = torch.zeros(NUM_ENVS, env.unwrapped.action_manager.total_action_dim, device=env.unwrapped.device)
            for _ in range(3):
                obs, *_ = env.step(action)
            sensors = env.unwrapped.scene.sensors
            yield {
                "rays": obs["rays"],
                "small": [sensors[n].data.output["distance_to_camera"][..., 0] for n in CAMERAS],
                "full": [sensors["full_" + n].data.output["distance_to_camera"][..., 0] for n in CAMERAS],
            }
        finally:
            env.close()


def test_rays_have_the_token_shape_and_stay_inside_the_depth_range(scene):
    rays = scene["rays"]
    assert rays.shape == (NUM_ENVS, 2, RAY_GRID**2, RAYS_PER_PATCH**2)
    assert rays.dtype == torch.float32
    assert torch.isfinite(rays).all()
    assert rays.min() >= 0.0 and rays.max() <= MAX_DEPTH
    assert rays.min() < MAX_DEPTH  # some rays hit something


def test_token_is_the_matching_block_of_the_depth_image(scene):
    rays, size = scene["rays"], RAYS_PER_PATCH
    for view, image in enumerate(scene["small"]):
        assert image.shape[1:] == (RAY_IMAGE_SIZE, RAY_IMAGE_SIZE)
        image = torch.where(image > 0.0, image, MAX_DEPTH).clamp(max=MAX_DEPTH)
        for row in (0, 3, 7):
            for col in (0, 5, 7):
                block = image[:, row * size : (row + 1) * size, col * size : (col + 1) * size]
                assert torch.equal(rays[:, view, row * RAY_GRID + col], block.reshape(NUM_ENVS, -1))


def test_rays_see_what_the_128_px_camera_sees(scene):
    """Pixel ``(i, j)`` of the 32 px image has its centre between pixels ``4i + 1`` and ``4i + 2`` of the 128 px one
    (centres at ``k + 0.5``), so it is compared with the mean of that 2 x 2 block. Edges differ; the median does not."""
    for small, full in zip(scene["small"], scene["full"]):
        small = torch.where(small > 0.0, small, MAX_DEPTH).clamp(max=MAX_DEPTH)
        full = torch.where(full > 0.0, full, MAX_DEPTH).clamp(max=MAX_DEPTH)
        centre = full[:, 1::RAYS_PER_PATCH, 1::RAYS_PER_PATCH], full[:, 2::RAYS_PER_PATCH, 2::RAYS_PER_PATCH]
        expected = (centre[0] + centre[1] + full[:, 1::4, 2::4] + full[:, 2::4, 1::4]) / 4
        error = (small - expected).abs()
        assert error.median() < 0.01, f"median error {error.median():.4f} m"
        assert (error < 0.05).float().mean() > 0.9


def test_wrist_camera_sees_the_gripper(scene):
    side, wrist = scene["rays"][:, 0], scene["rays"][:, 1]
    assert (wrist < FINGER_REACH).flatten(1).any(1).all()  # fingers (and the peg they hold) are in every wrist view
    assert not (side < FINGER_REACH).any()  # the side camera is farther than that from everything
