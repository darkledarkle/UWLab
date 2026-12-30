# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks that the TF32 lever changes the precision settings only inside ``alg.update()``."""

import torch

import pytest

from uwlab_rl.rsl_rl.update_tf32 import ppo_tf32


def _flags():
    return torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32


class _Alg:
    def __init__(self, fail=False):
        self.seen, self.fail = [], fail

    def update(self):
        self.seen.append(_flags())
        if self.fail:
            raise RuntimeError("update failed")
        return 1


@pytest.fixture(autouse=True)
def stock_flags():
    before = _flags()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


@pytest.mark.parametrize("enabled", [False, True])
def test_tf32_only_inside_the_update(enabled):
    alg = _Alg()
    with ppo_tf32(alg, enabled):
        assert alg.update() == 1 and _flags() == (False, False)
    assert alg.seen == [(enabled, enabled)]
    assert "update" not in vars(alg)


def test_flags_are_restored_when_the_update_raises():
    alg = _Alg(fail=True)
    with ppo_tf32(alg, True), pytest.raises(RuntimeError):
        alg.update()
    assert _flags() == (False, False)
