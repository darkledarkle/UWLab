# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of which speed levers the RGB task and its -Optimized copy turn on."""

import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import gymnasium as gym

import pytest

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.nist.utils.levers import LEVERS, apply_render_levers, resolve_levers

STOCK = "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0"
OPTIMIZED = "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-Optimized-v0"


def _resolve(task, **given):
    args = Namespace(task=task, **{**dict.fromkeys(LEVERS), **given})
    line = resolve_levers(args, gym.spec(task).kwargs.get("default_levers"))
    return {name: getattr(args, name) for name in LEVERS}, line


def test_stock_task_turns_nothing_on():
    values, line = _resolve(STOCK)
    assert values == LEVERS
    assert line == f"LEVERS_ACTIVE task={STOCK} none"


def test_optimized_task_turns_on_exactly_its_levers():
    values, line = _resolve(OPTIMIZED)
    assert values == {
        "skip_frozen_view_render": True,
        "skip_occluded_rays": True,
        "low_res_blurred_render": True,
        "disable_render_textures": True,
        "shadows_near_table_only": True,
        "side_camera_half_rate": True,
        "dino_conv_backend": "triton",
        "dino_fp16_accumulate": True,
        "ppo_packed_projections": True,
        "ppo_tiny_attention": True,
        "ppo_tf32": False,
        "expandable_segments": True,
        "solver": "world",
        "wide_contact_kernel": True,
    }
    assert line.split()[2:] == [
        "skip_frozen_view_render",
        "skip_occluded_rays",
        "low_res_blurred_render",
        "disable_render_textures",
        "shadows_near_table_only",
        "side_camera_half_rate",
        "dino_conv_backend=triton",
        "dino_fp16_accumulate",
        "ppo_packed_projections",
        "ppo_tiny_attention",
        "expandable_segments",
        "solver=world",
        "wide_contact_kernel",
    ]


def test_command_line_wins():
    values, line = _resolve(OPTIMIZED, ppo_tiny_attention=False, ppo_tf32=True, dino_conv_backend="cudnn")
    assert values["ppo_tiny_attention"] is False and values["ppo_tf32"] is True
    assert "ppo_tiny_attention" not in line and "ppo_tf32" in line and "conv_backend" not in line
    assert _resolve(STOCK, ppo_tiny_attention=True)[0]["ppo_tiny_attention"] is True


def test_optimized_is_the_same_task_otherwise():
    stock, optimized = gym.spec(STOCK), gym.spec(OPTIMIZED)
    assert optimized.entry_point == stock.entry_point
    assert {key: value for key, value in optimized.kwargs.items() if key != "default_levers"} == stock.kwargs


def test_unknown_lever_is_rejected():
    with pytest.raises(ValueError, match="Unknown default levers"):
        resolve_levers(Namespace(task=STOCK), {"no_such_lever": True})


def test_textures_lever_changes_only_the_renderer_setting():
    camera = lambda: Namespace(renderer_cfg=Namespace(enable_textures=True, enable_shadows=True))  # noqa: E731
    cfg = Namespace(scene=Namespace(side_camera=camera(), wrist_camera=camera()))
    apply_render_levers(cfg, Namespace(task=OPTIMIZED, disable_render_textures=False, side_camera_half_rate=False))
    assert cfg.scene.side_camera.renderer_cfg.enable_textures
    apply_render_levers(cfg, Namespace(task=OPTIMIZED, disable_render_textures=True, side_camera_half_rate=False))
    for name in ("side_camera", "wrist_camera"):
        renderer = getattr(cfg.scene, name).renderer_cfg
        assert not renderer.enable_textures and renderer.enable_shadows


def test_occluded_ray_flag_and_help():
    train = Path(__file__).resolve().parents[4] / "scripts_v2/nist/train.py"
    help_text = subprocess.check_output([sys.executable, str(train), "--help"], text=True)
    assert "--skip_occluded_rays" in help_text and "--no-skip_occluded_rays" in help_text
    assert "--low_res_blurred_render" in help_text and "--no-low_res_blurred_render" in help_text
    assert "occlusion paint" in " ".join(help_text.split())
    assert _resolve(OPTIMIZED, skip_occluded_rays=False)[0]["skip_occluded_rays"] is False
    assert _resolve(STOCK, skip_occluded_rays=True)[0]["skip_occluded_rays"] is True


def test_low_res_blur_overrides():
    assert _resolve(OPTIMIZED, low_res_blurred_render=False)[0]["low_res_blurred_render"] is False
    assert _resolve(STOCK, low_res_blurred_render=True)[0]["low_res_blurred_render"] is True
