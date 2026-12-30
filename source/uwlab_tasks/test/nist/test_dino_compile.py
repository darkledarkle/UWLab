# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the torch.compile arguments of the DINO observation term."""

import torch

import pytest

from uwlab_tasks.manager_based.manipulation.nist import rectangular_peg_pomdp_rgb_env_cfg as rgb_cfg
from uwlab_tasks.manager_based.manipulation.nist.mdp.dino import compile_kwargs


def _task_mode() -> str:
    return rgb_cfg.PomdpRGBObservationsCfg.DinoCfg().features.params["compile"]


def test_default_compile_is_the_mode_alone():
    """Without a backend choice the term compiles exactly as before."""
    mode = _task_mode()
    assert "conv_backend" not in rgb_cfg.PomdpRGBObservationsCfg.DinoCfg().features.params
    assert compile_kwargs(mode) == compile_kwargs(mode, "cudnn") == {"mode": mode}


@pytest.mark.parametrize("backend", ["triton", "triton-gemm"])
def test_triton_backends_keep_the_mode_settings(backend):
    """torch.compile refuses mode= with options=, so the mode's own settings must be in the options."""
    mode = _task_mode()
    kwargs = compile_kwargs(mode, backend)
    assert set(kwargs) == {"options"}
    for key, value in torch._inductor.list_mode_options(mode).items():
        assert kwargs["options"][key] == value
    assert kwargs["options"]["max_autotune"] is True
    assert kwargs["options"]["max_autotune_conv_backends"] == "TRITON"
    assert ("max_autotune_gemm_backends" in kwargs["options"]) == (backend == "triton-gemm")
    torch.compile(torch.nn.Linear(2, 2), dynamic=True, **kwargs)  # accepted; nothing compiles before a call


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="conv_backend"):
        compile_kwargs(_task_mode(), "cutlass")
