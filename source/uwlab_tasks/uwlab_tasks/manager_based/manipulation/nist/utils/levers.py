# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-task defaults for the training entry point's speed levers.

A task opts in by registering ``default_levers`` (flag name to value) in its gym kwargs. A flag given on the command
line wins over the task's default; a task without ``default_levers`` runs with every lever off.
"""

LEVERS = {
    "skip_frozen_view_render": False,
    "skip_occluded_rays": False,
    "low_res_blurred_render": False,
    "disable_render_textures": False,
    "shadows_near_table_only": False,
    "side_camera_half_rate": False,
    "dino_conv_backend": None,
    "dino_fp16_accumulate": False,
    "ppo_packed_projections": False,
    "ppo_tiny_attention": False,
    "ppo_tf32": False,
    "expandable_segments": False,
    "solver": "stock",
    "wide_contact_kernel": False,
}
"""Every lever's flag name and its value when neither the command line nor the task sets it."""


def resolve_levers(args, defaults: dict | None) -> str:
    """Fill the lever flags of ``args`` that are still None and return the start-up line naming the active ones."""
    defaults = defaults or {}
    if unknown := sorted(set(defaults) - set(LEVERS)):
        raise ValueError(f"Unknown default levers {unknown}; choose from {sorted(LEVERS)}")
    active = []
    for name, off in LEVERS.items():
        value = getattr(args, name)
        if value is None:
            value = defaults.get(name, off)
            setattr(args, name, value)
        # "cudnn" is the stock compile and "stock" the stock solve.
        if value and value not in ("cudnn", "stock"):
            active.append(name if value is True else f"{name}={value}")
    return f"LEVERS_ACTIVE task={args.task} {' '.join(active) or 'none'}"


CAMERAS = ("side_camera", "wrist_camera")


def apply_render_levers(cfg, args) -> None:
    """Set the levers that live in the environment config on ``cfg``, before the environment is built."""
    if args.disable_render_textures:
        for name in CAMERAS:
            renderer = getattr(getattr(cfg.scene, name, None), "renderer_cfg", None)
            if not hasattr(renderer, "enable_textures"):
                raise ValueError(f"--disable_render_textures: {args.task} has no ray-traced camera '{name}'")
            renderer.enable_textures = False
    if args.side_camera_half_rate:
        features = getattr(getattr(cfg.observations, "dino", None), "features", None)
        degradation = features.params.get("degradation") if features else None
        if not degradation:
            raise ValueError(f"--side_camera_half_rate: {args.task} has no vision degradation to hold frames with")
        period = [2 if sensor.name == "side_camera" else 1 for sensor in features.params["sensor_cfgs"]]
        features.params["degradation"] = {**degradation, "camera_period": period}
