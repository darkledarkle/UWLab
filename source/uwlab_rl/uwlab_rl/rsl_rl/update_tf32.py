# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in TF32 matrix multiplications and convolutions for the PPO update alone.

The NIST tasks run float32 matrix multiplications (``physics_allow_tf32=False``). This lever allows TF32 on CUDA
matmuls and cuDNN convolutions while ``alg.update()`` runs, and puts both settings back when it returns, so the
rollout (physics, rendering, DINO, policy inference) is untouched. The update is not bit-identical to stock.
"""

from __future__ import annotations

import os
import torch
from contextlib import contextmanager
from unittest.mock import patch

LEVER = "PPO_TF32"


@contextmanager
def ppo_tf32(alg, enabled: bool = False):
    """Run ``alg.update()`` with TF32 allowed for the duration of the scope; does nothing when ``enabled`` is False."""
    if not enabled:
        print(f"{LEVER}=false reason=not requested rank={int(os.environ.get('RANK', '0'))}", flush=True)
        yield
        return
    stock_update = alg.update

    def update(*args, **kwargs):
        before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        try:
            return stock_update(*args, **kwargs)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before

    print(f"{LEVER}=true rank={int(os.environ.get('RANK', '0'))}", flush=True)
    with patch.object(alg, "update", update):
        yield
