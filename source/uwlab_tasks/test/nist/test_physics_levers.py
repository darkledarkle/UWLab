# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of the physics levers' launch patch and step-graph handling."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import warp as wp

from uwlab_tasks.manager_based.manipulation.nist.utils.physics_levers import (
    CONTACT_KERNEL,
    physics_levers,
    wide_contact_kernel,
)


def _launches(kernel_key, dim, last_input):
    seen = []
    with patch.object(wp, "launch", lambda *args, **kwargs: seen.append(kwargs)):
        with wide_contact_kernel():
            wp.launch(kernel=SimpleNamespace(key=kernel_key), dim=dim, inputs=["pairs", last_input], block_dim=128)
    return seen[0]


def test_contact_kernel_gets_twice_the_threads_in_blocks_of_32():
    got = _launches(CONTACT_KERNEL, 1000, 1000)
    assert (got["dim"], got["inputs"], got["block_dim"]) == (1984, ["pairs", 1984], 32)


def test_other_kernels_are_untouched():
    got = _launches("something_else", 1000, 7)
    assert (got["dim"], got["inputs"], got["block_dim"]) == (1000, ["pairs", 7], 128)


def test_unexpected_contact_kernel_signature_is_an_error():
    with pytest.raises(RuntimeError, match="thread count"):
        _launches(CONTACT_KERNEL, 1000, 7)


def test_the_real_newton_kernel_has_the_patched_name():
    from newton._src.geometry.contact_reduction_global import mesh_triangle_contacts_to_reducer_kernel

    assert mesh_triangle_contacts_to_reducer_kernel.key == CONTACT_KERNEL


def test_no_lever_leaves_the_step_graph_alone():
    with physics_levers(None):  # would fail on any attribute access
        pass


def test_wide_contacts_drops_the_step_graph_on_entry_and_exit():
    dropped, stock = [], wp.launch
    backend = SimpleNamespace(invalidate_graph=lambda: dropped.append(wp.launch is stock))
    env = SimpleNamespace(sim=SimpleNamespace(backend_manager=SimpleNamespace(backend=backend)))
    with physics_levers(env, wide_contacts=True):
        assert wp.launch is not stock
    assert wp.launch is stock and len(dropped) == 2
