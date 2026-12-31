# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The six SGS NIST assembly tasks with symmetric point-cloud PPO."""

import gymnasium as gym

TASK_CONFIGS = {
    "Rod-Insert": ("rel_osc_env_cfg", "NISTRelOSCSim2RealRealisticDREnvCfg"),
    "Rectangular-Peg-Insert": ("rectangular_peg_env_cfg", "NISTRectangularPeg16RelOSCSim2RealEnvCfg"),
    "Waterproof-Insert": ("connector_env_cfg", "NISTConnectorWaterproofRelOSCSim2RealEnvCfg"),
    "BNC-Insert": ("connector_env_cfg", "NISTConnectorBNCRelOSCSim2RealEnvCfg"),
    "Gear-Mesh": ("gear_mesh_env_cfg", "NISTGearMeshMediumRelOSCSim2RealEnvCfg"),
    "Nut-Thread": ("nut_thread_env_cfg", "NISTNutThreadRelOSCSim2RealRealisticDREnvCfg"),
}

for name, (module, config) in TASK_CONFIGS.items():
    gym.register(
        id=f"UW-{name}-Ur7e-v0",
        entry_point="uwlab_tasks.manager_based.manipulation.newton_env:AssemblyNewtonEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{module}:{config}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:NISTSim2RealPPORunnerCfg",
        },
    )

# Kept out of TASK_CONFIGS: this variant departs from the published six-task recipe.
gym.register(
    id="UW-Rectangular-Peg-Insert-Ur7e-Pomdp-v0",
    entry_point="uwlab_tasks.manager_based.manipulation.newton_env:AssemblyNewtonEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rectangular_peg_pomdp_env_cfg:NISTRectangularPeg16PomdpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:NISTPomdpPPORunnerCfg",
    },
)

_POMDP_RGB_KWARGS = {
    "env_cfg_entry_point": f"{__name__}.rectangular_peg_pomdp_rgb_env_cfg:NISTRectangularPeg16PomdpRGBEnvCfg",
    "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:NISTPomdpRGBPPORunnerCfg",
    "reset_bank_task": "UW-Rectangular-Peg-Insert-Ur7e-Pomdp-v0",  # same resets and physics
}

gym.register(
    id="UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-v0",
    entry_point="uwlab_tasks.manager_based.manipulation.newton_env:AssemblyNewtonEnv",
    disable_env_checker=True,
    kwargs=dict(_POMDP_RGB_KWARGS),
)

_OPTIMIZED_LEVERS = {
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
    "expandable_segments": True,
}

# The same environment and agent, with the training entry point's speed levers on by default (see utils/levers.py).
# None of them changes physics. The image, the DINO features and the PPO update differ from stock.
gym.register(
    id="UW-Rectangular-Peg-Insert-Ur7e-Pomdp-RGB-Optimized-v0",
    entry_point="uwlab_tasks.manager_based.manipulation.newton_env:AssemblyNewtonEnv",
    disable_env_checker=True,
    kwargs={
        **_POMDP_RGB_KWARGS,
        "default_levers": _OPTIMIZED_LEVERS,
    },
)

# Collect on the state ID and replay that geometry's bank on either RGB variant.
for _part, _config in (("Keyed", "Keyed"), ("Plain-Round", "PlainRound")):
    _base = f"UW-{_part}-Peg-Insert-Ur7e-Pomdp"
    _module = f"{__name__}.keyed_peg_env_cfg"
    _variants = [("", "", {}), ("-RGB", "RGB", {})]
    if _part == "Keyed":
        _variants.append(("-RGB-Optimized", "RGB", _OPTIMIZED_LEVERS))
    for _suffix, _rgb, _levers in _variants:
        gym.register(
            id=f"{_base}{_suffix}-v0",
            entry_point="uwlab_tasks.manager_based.manipulation.newton_env:AssemblyNewtonEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{_module}:{_config}Peg{_rgb}EnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:NISTPomdp{_rgb}PPORunnerCfg",
                **({"reset_bank_task": f"{_base}-v0"} if _rgb else {}),
                **({"default_levers": _levers} if _levers else {}),
            },
        )

for _task in ("Rod", "Gear", "Nut"):
    gym.register(
        id=f"UW-NIST-{_task}-Ur7e-RGBDAgger-v0",
        entry_point="uwlab_tasks.manager_based.manipulation.newton_env:AssemblyNewtonEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rgb_dagger_cfg:NIST{_task}RGBDAggerCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rgb_dagger_cfg:NIST{_task}RGBDAggerRunnerCfg",
        },
    )
