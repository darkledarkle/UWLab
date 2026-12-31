# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Opt-in regroupings of the physics step's GPU kernels: the same equations and tolerances in different launches.

* ``solver="world"``: one thread block per world runs that world's Newton loop (:mod:`.world_solve`), instead of a
  batch-wide kernel per loop stage with every world waiting for the slowest one.
* ``wide_contacts``: Newton's mesh-triangle contact kernel with twice the threads, in blocks of 32. Its threads
  stride over the triangle pairs, so they visit the same pairs.

Neither is bit-identical to stock: float32 sums run in a different order.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import warp as wp

CONTACT_KERNEL = "mesh_triangle_contacts_to_reducer_kernel"
THREADS, BLOCK = 2, 32


@contextmanager
def wide_contact_kernel():
    """Launch :data:`CONTACT_KERNEL` with :data:`THREADS` times the threads; every other launch is passed through.

    The kernel's last input is its grid stride (the total thread count), which is changed together with ``dim``.
    """
    stock_launch, seen = wp.launch, []

    def launch(*args, **kwargs):
        kernel = args[0] if args else kwargs.get("kernel")
        if getattr(kernel, "key", None) != CONTACT_KERNEL:
            return stock_launch(*args, **kwargs)
        inputs = list(kwargs["inputs"])
        if inputs[-1] != kwargs["dim"]:
            raise RuntimeError(f"{CONTACT_KERNEL}: the last input is not the thread count; unsupported Newton version")
        threads = kwargs["dim"] * THREADS // BLOCK * BLOCK
        inputs[-1] = threads
        if not seen:
            seen.append(threads)
            print(f"WIDE_CONTACTS_LAUNCH threads={kwargs['dim']}->{threads} block_dim={BLOCK}", flush=True)
        kwargs.update(dim=threads, inputs=inputs, block_dim=BLOCK)
        return stock_launch(*args, **kwargs)

    with patch.object(wp, "launch", launch):
        yield


@contextmanager
def physics_levers(env, solver: str = "stock", wide_contacts: bool = False):
    """Run the environment's physics with the requested levers for the duration of the scope.

    The captured step graph is dropped on entry and exit, so the next step records the selected kernels.
    """
    print(f"WIDE_CONTACT_KERNEL={'true' if wide_contacts else 'false reason=not requested'}", flush=True)
    if solver == "stock":
        print("SOLVER_WORLD=false reason=not requested", flush=True)
    if solver == "stock" and not wide_contacts:
        yield
        return
    backend = env.sim.backend_manager.backend
    with ExitStack() as stack:
        if solver == "world":
            from .world_solve import installed, unsupported

            model, data = backend.solver.mjw_model, backend.solver.mjw_data
            reason = unsupported(model, data)
            print(f"SOLVER_WORLD={'false reason=' + reason if reason else 'true'}", flush=True)
            stack.enter_context(installed(model, data, "world"))
        if wide_contacts:
            stack.enter_context(wide_contact_kernel())
        backend.invalidate_graph()
        try:
            yield
        finally:
            backend.invalidate_graph()
