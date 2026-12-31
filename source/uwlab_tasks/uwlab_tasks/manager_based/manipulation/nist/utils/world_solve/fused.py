# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""One thread block owns a world's Newton loop (MJWarp 4.1.0), in place of the loop of batch-wide kernels."""

from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from unittest.mock import patch
import warnings

import warp as wp
from mujoco_warp._src import solver, types
from mujoco_warp._src.block_cholesky import solve_search_sums
from mujoco_warp._src.support import mul_m_indices
from .linesearch import linesearch

barrier = solver._syncthreads


@lru_cache(None)
def iteration_kernel(nv_pad, stage):
    # 0 = one-block prototype, 1/2 = line search / Newton direction around stock EFC.
    @wp.kernel(
        module="unique",
        module_options={"enable_backward": False, "fast_math": stage != 2},
    )
    def world_newton(
        nv: int,
        njmax: int,
        iterations: int,
        ls_iterations: int,
        warn: int,
        tolerance: wp.array[float],
        ls_tolerance: wp.array[float],
        inertia: wp.array[float],
        rowadr: wp.array[int],
        entry: wp.array[wp.uint64],
        M: wp.array2d[float],
        ne: wp.array[int],
        nf: wp.array[int],
        nefc: wp.array[int],
        smooth: wp.array2d[float],
        J: wp.array3d[float],
        D: wp.array2d[float],
        loss: wp.array2d[float],
        H: wp.array3d[float],
        jar: wp.array2d[float],
        jv: wp.array2d[float],
        mv: wp.array2d[float],
        grad: wp.array2d[float],
        search: wp.array2d[float],
        search_dot: wp.array[float],
        grad_dot: wp.array[float],
        decrement: wp.array[float],
        scale: wp.array[float],
        unchanged: wp.array[bool],
        alpha: wp.array[float],
        improvement: wp.array[float],
        exhausted: wp.array[bool],
        flips: wp.array2d[int],
        nflip: wp.array[int],
        nchanged: wp.array[int],
        done: wp.array[bool],
        qacc: wp.array2d[float],
        Ma: wp.array2d[float],
        force: wp.array2d[float],
        state: wp.array2d[int],
        qfrc: wp.array2d[float],
        niter: wp.array[int],
        overflow: wp.array[int],
        nsolving: wp.array[int],
    ):
        w, lane = wp.tid()
        rows = wp.min(njmax, nefc[w])
        if wp.static(stage == 1):
            if lane == 0:
                nflip[w] = 0
                nchanged[w] = 0
        passes = 1
        if wp.static(stage == 0):
            passes = iterations
        for iteration in range(passes):
            if done[w]:
                break

            if wp.static(stage != 2):
                # support.mul_m_kernel uses the CSR gather even for a dense constraint Jacobian.
                if lane < nv and not unchanged[w]:
                    total = float(0.0)
                    for e in range(rowadr[lane], rowadr[lane + 1]):
                        col, adr = mul_m_indices(entry[e])
                        total += M[w, adr] * search[w, col]
                    mv[w, lane] = total
                barrier()
                linesearch(
                    w,
                    lane,
                    ls_iterations,
                    warn,
                    nv,
                    tolerance,
                    ls_tolerance,
                    ne,
                    nf,
                    nefc,
                    smooth,
                    J,
                    D,
                    loss,
                    njmax,
                    inertia,
                    scale,
                    decrement,
                    unchanged,
                    jar,
                    search,
                    search_dot,
                    mv,
                    jv,
                    qacc,
                    Ma,
                    overflow,
                    jar,
                    jv,
                    improvement,
                    alpha,
                    exhausted,
                )
            if wp.static(stage == 0):
                if lane == 0:
                    nflip[w] = 0
                    nchanged[w] = int(exhausted[w])
                barrier()

                # solver._update_constraint_efc and _eval_constraint, pyramidal branch.
                for r in range(lane, rows, wp.block_dim()):
                    previous = state[w, r]
                    jaref = jar[w, r]
                    f = -D[w, r] * jaref
                    current = int(types.ConstraintState.QUADRATIC.value)
                    if r >= ne[w] + nf[w]:
                        if jaref >= 0.0:
                            f = 0.0
                            current = int(types.ConstraintState.SATISFIED.value)
                    elif r >= ne[w]:
                        friction = loss[w, r]
                        # _eval_constraint uses ordinary IEEE division outside the fast-math line search.
                        threshold = solver._div_rn(friction, wp.where(D[w, r] != 0.0, D[w, r], types.MJ_MINVAL))
                        if jaref <= -threshold:
                            f = friction
                            current = int(types.ConstraintState.LINEARNEG.value)
                        elif jaref >= threshold:
                            f = -friction
                            current = int(types.ConstraintState.LINEARPOS.value)
                    force[w, r] = f
                    state[w, r] = current
                    if previous != current:
                        wp.atomic_add(nchanged, w, 1)
                        if (
                            previous == types.ConstraintState.QUADRATIC.value
                            or current == types.ConstraintState.QUADRATIC.value
                        ):
                            flips[w, wp.atomic_add(nflip, w, 1)] = r
                barrier()

            if wp.static(stage != 1):
                if nchanged[w] == 0:
                    # solver._update_gradient_zero_grad_dot, stable-state quadratic ray.
                    if lane == 0:
                        sigma = scale[w]
                        new_sigma = sigma - alpha[w]
                        ratio = float(0.0)
                        if sigma != 0.0:
                            ratio = solver._div_rn(new_sigma, sigma)
                        scale[w] = new_sigma
                        grad_dot[w] *= ratio * ratio
                        decrement[w] *= ratio * ratio
                        unchanged[w] = True
                else:
                    # solver._update_gradient_h_incremental, same triangular entries and f32 sum.
                    for element in range(lane, nv * (nv + 1) // 2, wp.block_dim()):
                        col = (int(wp.sqrt(float(1 + 8 * element))) - 1) // 2
                        row = element - col * (col + 1) // 2
                        delta = float(0.0)
                        for i in range(nflip[w]):
                            r = flips[w, i]
                            x = J[w, r, row]
                            y = J[w, r, col]
                            if x != 0.0 and y != 0.0:
                                if state[w, r] == types.ConstraintState.QUADRATIC.value:
                                    delta += D[w, r] * x * y
                                else:
                                    delta -= D[w, r] * x * y
                        if delta != 0.0:
                            H[w, row, col] += delta

                    # solver._update_constraint_init_qfrc_constraint_dense and _update_gradient_grad.
                    if lane == 0:
                        grad_dot[w] = 0.0
                        scale[w] = 1.0
                        unchanged[w] = False
                    barrier()
                    if lane < nv:
                        generalized = float(0.0)
                        for r in range(rows):
                            generalized += J[w, r, lane] * force[w, r]
                        qfrc[w, lane] = generalized
                        g = Ma[w, lane] - smooth[w, lane] - generalized
                        grad[w, lane] = g
                        wp.atomic_add(grad_dot, w, g * g)
                    barrier()

                    # solver._update_gradient_cholesky, including identity/zero padding prepared by stock init.
                    tile_size = wp.static(nv_pad)
                    htile = wp.tile_load(H[w], shape=(tile_size, tile_size))
                    wp.tile_cholesky_inplace(htile, fill_mode="upper")
                    rhs = wp.tile_load(grad[w], shape=tile_size)
                    sol = wp.tile_cholesky_solve(htile, rhs, fill_mode="upper")
                    sums = wp.tile_reduce(wp.add, wp.tile_map(solve_search_sums, rhs, sol))[0]
                    search_dot[w] = sums[0]
                    decrement[w] = sums[1]
                    wp.tile_store(search[w], wp.tile_map(wp.mul, sol, -1.0))

                barrier()
                # solver._solve_done. No batch counter is needed inside a per-world loop.
                if lane == 0:
                    niter[w] += 1
                    tol = tolerance[w % tolerance.shape[0]]
                    gain = inertia[w] * improvement[w]
                    converged = (
                        alpha[w] == 0.0
                        or (gain > 0.0 and gain < tol)
                        or inertia[w] * wp.sqrt(grad_dot[w]) < tol
                        or inertia[w] * 0.5 * decrement[w] < tol
                    )
                    if niter[w] == iterations and not converged:
                        overflow[w] = overflow[w] | int(types.OverflowType.ITERATIONS)
                        if warn & int(types.OverflowType.ITERATIONS):
                            wp.printf("world Newton iteration cap reached: %d\n", iterations)
                    done[w] = converged or niter[w] == iterations
                    if wp.static(stage == 2):
                        if done[w]:
                            wp.atomic_sub(nsolving, 0, 1)
                barrier()

    return world_newton


def unsupported(m, d):
    if version("mujoco-warp") != "4.1.0":
        return "requires the inspected MJWarp 4.1.0 ABI"
    if m.is_sparse or m.nv != 18 or m.nv > types.H_ONE_TILE_MAX or d.M.ndim != 2:
        return "requires dense 18-DoF Newton with a one-tile Hessian and CSR inertia"
    if (
        m.opt.solver != types.SolverType.NEWTON
        or m.opt.cone != types.ConeType.PYRAMIDAL
        or m.opt.integrator != types.IntegratorType.IMPLICITFAST
    ):
        return "requires IMPLICITFAST pyramidal Newton"
    if m.opt.enableflags & types.EnableBit.SLEEP or m.opt.deterministic or m.opt.noslip_iterations:
        return "sleep, deterministic, or noslip variant"
    if (
        not m.opt.graph_conditional
        or not d.qacc.device.is_cuda
        or not m.opt.iterations
        or m.block_dim.linesearch_iterative != 32
        or m.block_dim.update_gradient_cholesky != 32
    ):
        return "requires conditional CUDA solve and stock 32-lane reduction widths"


@contextmanager
def installed(m, d, arm="stock"):
    """Patch only the selected solve's conditional loop, before capturing its graph."""
    if arm == "stock":
        yield
        return
    if arm not in ("fast", "world"):
        raise ValueError(arm)
    reason = unsupported(m, d)
    if reason:
        warnings.warn("FAST SOLVER FALLBACK TO STOCK: " + reason, RuntimeWarning)
        yield
        return
    original = solver._solve
    capture_while = wp.capture_while

    def solve(model, data, ctx, compact=False):
        if model is not m or data is not d or compact:
            return original(model, data, ctx, compact)

        def run_loop(condition, while_body, **kwargs):
            if while_body is not solver._solver_iteration:
                return capture_while(condition, while_body=while_body, **kwargs)
            opt, efc = m.opt, d.efc
            inputs = [
                m.nv,
                d.njmax,
                opt.iterations,
                opt.ls_iterations,
                int(opt.warn_overflow),
                opt.tolerance,
                opt.ls_tolerance,
                ctx.inertia_scale,
                m.M_mulm_rowadr,
                m.M_mulm_entry,
                d.M,
                d.ne,
                d.nf,
                d.nefc,
                d.qfrc_smooth,
                efc.J,
                efc.D,
                efc.frictionloss,
                ctx.h,
                ctx.Jaref,
                ctx.jv,
                ctx.mv,
                ctx.grad,
                ctx.search,
                ctx.search_dot,
                ctx.grad_dot,
                ctx.newton_decrement,
                ctx.grad_scale,
                ctx.search_unchanged,
                ctx.alpha,
                ctx.improvement,
                ctx.ls_exhausted,
                ctx.quad_changed_ids,
                ctx.quad_changed_count,
                ctx.state_changed_count,
                ctx.done,
                d.qacc,
                efc.Ma,
                efc.force,
                efc.state,
                d.qfrc_constraint,
                d.solver_niter,
                d.overflow,
                condition,
            ]

            def phase(stage):
                wp.launch_tiled(
                    iteration_kernel(m.nv_pad, stage),
                    dim=d.nworld,
                    block_dim=32,
                    inputs=inputs,
                )

            if arm == "world":
                phase(0)
                return

            row_kernel = solver._update_constraint_efc(True, False, False, False)
            # One stock-sized CTA per world. Its strided loop handles every active
            # row up to njmax. Keep stock's multi-warp state-change append pattern.
            stride = min(d.njmax, 256)  # Warp 1.20.1 launch defaults to 256 threads.

            def staged_iteration():
                phase(1)
                wp.launch(
                    row_kernel,
                    dim=(d.nworld, stride),
                    inputs=[
                        opt.impratio_invsqrt,
                        d.ne,
                        d.nf,
                        d.nefc,
                        d.contact.friction,
                        d.contact.dim,
                        d.contact.efc_address,
                        efc.type,
                        efc.id,
                        efc.D,
                        efc.frictionloss,
                        d.njmax,
                        stride,
                        ctx.Jaref,
                        ctx.ls_exhausted,
                        ctx.done,
                        efc.force,
                        efc.state,
                        ctx.quad_changed_ids,
                        ctx.quad_changed_count,
                        ctx.state_changed_count,
                        None,
                        None,
                        None,
                    ],
                )
                phase(2)

            return capture_while(condition, while_body=staged_iteration)

        with patch.object(wp, "capture_while", run_loop):
            return original(model, data, ctx, compact)

    with patch.object(solver, "_solve", solve):
        yield
