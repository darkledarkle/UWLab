# SPDX-License-Identifier: BSD-3-Clause
"""Registration, geometry-specific reset banks and the RGB observation contract."""

from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
import warp as wp
from isaaclab_tasks.utils import load_cfg_from_registry

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.nist.mdp.keyed_peg import keyed_peg_progress
from uwlab_tasks.manager_based.manipulation.nist.mdp.vision_degradation import CONFIGS


@pytest.mark.parametrize(("name", "asset"), [("Keyed", "keyed"), ("Plain-Round", "plain")])
def test_state_and_rgb_share_one_geometry_specific_bank(name, asset):
    base = f"UW-{name}-Peg-Insert-Ur7e-Pomdp"
    rgb = f"{base}-RGB-v0"
    state = f"{base}-v0"
    assert gym.spec(rgb).kwargs["reset_bank_task"] == state
    cfg, state_cfg = [load_cfg_from_registry(task, "env_cfg_entry_point") for task in (rgb, state)]
    for env in (cfg, state_cfg):
        for piece, scene_asset in (("rod", env.scene.rod), ("board", env.scene.nistboard)):
            path = Path(scene_asset.spawn.usd_path)
            assert path.name == f"{piece}_{asset}.usda" and path.is_file()
        assert env.terminations.progress_context.func is keyed_peg_progress
        assert env.terminations.progress_context.params["xy_thresh"] == 0.0025
        assert env.events.reset_positioning.params.get("sgs_estimator", "table") == "table"
    families = cfg.events.reset_positioning.params["reset_term"].params["strategies"]
    assert set(state_cfg.events.reset_positioning.params["reset_term"].params["strategies"]) == set(families)
    assert len(families) == (5 if name == "Keyed" else 4)
    assert cfg.events.reset_positioning.params["sgs_vision_term"] == "dino.features"
    assert set(cfg.observations.dino.features.params["degradation"]["weights"]) == set(CONFIGS)
    assert cfg.scene.side_camera.width == cfg.scene.wrist_camera.width == 128
    assert cfg.decimation * cfg.sim.dt == pytest.approx(0.05)


def test_keyed_optimized_uses_the_rectangular_levers():
    suffix = "Peg-Insert-Ur7e-Pomdp-RGB-Optimized-v0"
    optimized = gym.spec(f"UW-Keyed-{suffix}").kwargs
    assert optimized["default_levers"] == gym.spec(f"UW-Rectangular-{suffix}").kwargs["default_levers"]
    stock = gym.spec("UW-Keyed-Peg-Insert-Ur7e-Pomdp-RGB-v0").kwargs
    assert {key: value for key, value in optimized.items() if key != "default_levers"} == stock


@pytest.mark.parametrize(
    ("part", "suffix"),
    [(part, suffix) for part in ("Rectangular", "Keyed", "Plain-Round") for suffix in ("", "-RGB")]
    + [(part, "-RGB-Optimized") for part in ("Rectangular", "Keyed")],
)
def test_registered_peg_uses_endpoint_wrist_by_default(part, suffix):
    task = f"UW-{part}-Peg-Insert-Ur7e-Pomdp{suffix}-v0"
    assert gym.spec(task).entry_point.endswith(":AssemblyNewtonEnv")
    assert load_cfg_from_registry(task, "env_cfg_entry_point").average_wrist_wrench is False


def test_workspace_termination_uses_same_world_tip_for_both_asset_origins():
    from uwlab_tasks.manager_based.manipulation.nist.mdp.terminations import rod_out_of_bound

    cfg = load_cfg_from_registry("UW-Keyed-Peg-Insert-Ur7e-Pomdp-v0", "env_cfg_entry_point")
    params = cfg.terminations.rod_oob.params
    # Upright near the floor and horizontal near the x edge: only the tip crosses the boundary.
    q = 0.5**0.5
    root = torch.tensor([[0.5, 0.0, -0.08], [0.01, 0.0, 0.0], [0.5, 0.0, 0.5]])
    rotation = torch.tensor([[0., 0., 0., 1.], [0., q, 0., q], [0., 0., 0., 1.]])
    origin = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    rod = SimpleNamespace(root_pos_w=wp.from_torch(root + origin), root_quat_w=wp.from_torch(rotation))

    class Scene(dict):
        env_origins = origin

    env = SimpleNamespace(scene=Scene(rod=SimpleNamespace(data=rod)))
    assert rod_out_of_bound(env, **params).tolist() == [True, True, False]
    tip = root + torch.tensor([[0., 0., -0.026], [-0.026, 0., 0.], [0., 0., -0.026]])
    rod.root_pos_w = wp.from_torch(tip + origin)
    assert rod_out_of_bound(env, params["bounds"]).tolist() == [True, True, False]
