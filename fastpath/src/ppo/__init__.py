"""Opt in with PPO.construct_algorithm(obs, env, fast_config(registered_cfg), device)."""
from copy import deepcopy


def fast_config(cfg):
    if cfg["algorithm"]["class_name"] != "uwlab_rl.rsl_rl.return_head_ppo:ReturnHeadPPO":
        raise ValueError("Expected the registered ReturnHeadPPO config")
    cfg = deepcopy(cfg)
    cfg["algorithm"]["class_name"] = "src.ppo.packed:PackedReturnHeadPPO"
    return cfg
