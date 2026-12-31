# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Opt-in regroupings of the physics step's GPU kernels: the same equations and tolerances in different launches.

* ``solver="world"``: one thread block per world runs that world's Newton loop (:mod:`.world_solve`), instead of a
  batch-wide kernel per loop stage with every world waiting for the slowest one.

Neither is bit-identical to stock: float32 sums run in a different order.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager


@contextmanager
def physics_levers(env, solver: str = "stock"):
    """Run the environment's physics with the requested levers for the duration of the scope.

    The captured step graph is dropped on entry and exit, so the next step records the selected kernels.
    """
    if solver == "stock":
        print("SOLVER_WORLD=false reason=not requested", flush=True)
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
        backend.invalidate_graph()
        try:
            yield
        finally:
            backend.invalidate_graph()
