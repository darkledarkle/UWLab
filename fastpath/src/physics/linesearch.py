# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Dense pyramidal Newton specialization of MJWarp 4.1.0 _linesearch_iterative_kernel.
The caller supplies the world and lane of the stock 32-lane reduction.
"""

import warp as wp
from mujoco_warp._src import math, types
from mujoco_warp._src.solver import (
    _ALPHA_NOISE_EPS,
    _compute_efc_eval_pt_pyramidal as _compute_efc_eval_pt,
    _compute_efc_eval_pt_3alphas_pyramidal as _compute_efc_eval_pt_3alphas,
    _eval_pt,
    _eval_pt_3alphas,
    _in_bracket,
    _syncthreads,
    OverflowType,
)


@wp.func
def linesearch(
    worldid: int,
    tid: int,
    LS_ITERATIONS: int,
    warn_overflow: int,
    nv: int,
    opt_tolerance: wp.array[float],
    opt_ls_tolerance: wp.array[float],
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    qfrc_smooth_in: wp.array2d[float],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    njmax_in: int,
    ctx_inertia_scale_in: wp.array[float],
    ctx_grad_scale_in: wp.array[float],
    ctx_newton_decrement_in: wp.array[float],
    ctx_search_unchanged_in: wp.array[bool],
    ctx_Jaref_in: wp.array2d[float],
    ctx_search_in: wp.array2d[float],
    ctx_search_dot_in: wp.array[float],
    ctx_mv_in: wp.array2d[float],
    ctx_jv_in: wp.array2d[float],
    qacc_out: wp.array2d[float],
    efc_Ma_out: wp.array2d[float],
    overflow_out: wp.array[int],
    ctx_Jaref_out: wp.array2d[float],
    ctx_jv_out: wp.array2d[float],
    ctx_improvement_out: wp.array[float],
    ctx_alpha_out: wp.array[float],
    ctx_ls_exhausted_out: wp.array[bool],
):
    nefc = wp.min(njmax_in, nefc_in[worldid])
    ne = wp.min(nefc, ne_in[worldid])
    nf = nf_in[worldid]
    recompute_jv = True
    recompute_jv = not ctx_search_unchanged_in[worldid]
    if recompute_jv:
        for efcid in range(tid, nefc, wp.block_dim()):
            jv = float(0.0)
            for i in range(nv):
                jv += efc_J_in[worldid, efcid, i] * ctx_search_in[worldid, i]
            ctx_jv_out[worldid, efcid] = jv
    _syncthreads()
    tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]
    ls_tolerance = opt_ls_tolerance[worldid % opt_ls_tolerance.shape[0]]
    snorm = wp.sqrt(ctx_search_dot_in[worldid])
    gtol = tolerance * ls_tolerance * snorm / ctx_inertia_scale_in[worldid]
    local_gauss = wp.vec2(0.0)
    for dofid in range(tid, nv, wp.block_dim()):
        search = ctx_search_in[worldid, dofid]
        local_gauss += wp.vec2(
            search * (efc_Ma_out[worldid, dofid] - qfrc_smooth_in[worldid, dofid]),
            0.5 * search * ctx_mv_in[worldid, dofid],
        )
    for efcid in range(tid, ne, wp.block_dim()):
        jv = ctx_jv_in[worldid, efcid]
        jvD = jv * efc_D_in[worldid, efcid]
        local_gauss += wp.vec2(jvD * ctx_Jaref_in[worldid, efcid], 0.5 * jv * jvD)
    grad_scale = float(0.0)
    grad_scale = ctx_grad_scale_in[worldid]
    lo_alpha_in = grad_scale
    local_p0 = wp.vec3(0.0)
    local_lo_in = wp.vec4(0.0)
    for efcid in range(ne + tid, nefc, wp.block_dim()):
        local_lo_in += _compute_efc_eval_pt(
            efcid,
            lo_alpha_in,
            ne,
            nf,
            efc_D_in[worldid, efcid],
            efc_frictionloss_in[worldid],
            ctx_Jaref_in[worldid, efcid],
            ctx_jv_in[worldid, efcid],
        )
    lo_in_rows = wp.vec3(0.0)
    initial6 = types.vec6(
        local_gauss[0],
        local_gauss[1],
        local_lo_in[0],
        local_lo_in[1],
        local_lo_in[2],
        local_lo_in[3],
    )
    initial6_sum = wp.tile_reduce(wp.add, wp.tile(initial6, preserve_type=True))[0]
    ctx_quad_gauss = wp.vec3(0.0, initial6_sum[0], initial6_sum[1])
    lo_in_rows = wp.vec3(initial6_sum[2], initial6_sum[3], initial6_sum[4])
    newton_decrement = ctx_newton_decrement_in[worldid]
    p0 = wp.vec3(
        0.0,
        -math.safe_div(newton_decrement, grad_scale),
        math.safe_div(newton_decrement, grad_scale * grad_scale),
    )
    rows_cost = initial6_sum[5]
    rows_hessian = p0[2] - 2.0 * ctx_quad_gauss[2]
    p0_delta = wp.vec3(0.0, p0[1], p0[2])
    q1_abs = wp.sqrt(2.0 * wp.max(rows_cost, 0.0) * wp.max(rows_hessian, 0.0)) + wp.abs(
        ctx_quad_gauss[1]
    )
    gtol_accept = wp.max(gtol, _ALPHA_NOISE_EPS * q1_abs)
    noise_floor = float(0.0)
    noise_floor = _ALPHA_NOISE_EPS * wp.max(1.0, math.safe_div(q1_abs, p0[2]))
    alpha = float(0.0)
    improvement = float(0.0)
    ls_converged = wp.abs(p0[1]) < _ALPHA_NOISE_EPS * q1_abs
    lo_in = _eval_pt(ctx_quad_gauss, lo_alpha_in) + lo_in_rows
    if not ls_converged:
        if wp.abs(lo_in[1]) < gtol_accept and lo_in[0] < 0.0:
            ls_converged = True
            alpha = lo_alpha_in
            improvement = -lo_in[0]
    if not ls_converged:
        lo_less = lo_in[1] < p0[1]
        lo = wp.where(lo_less, lo_in, p0_delta)
        lo_alpha = wp.where(lo_less, lo_alpha_in, 0.0)
        hi = wp.where(lo_less, p0_delta, lo_in)
        hi_alpha = wp.where(lo_less, 0.0, lo_alpha_in)
        for _ in range(LS_ITERATIONS):
            lo_next_alpha = lo_alpha - math.safe_div(lo[1], lo[2])
            hi_next_alpha = hi_alpha - math.safe_div(hi[1], hi[2])
            mid_alpha = 0.5 * (lo_alpha + hi_alpha)
            local_lo = wp.vec3(0.0)
            local_hi = wp.vec3(0.0)
            local_mid = wp.vec3(0.0)
            for efcid in range(ne + tid, nefc, wp.block_dim()):
                r_lo, r_hi, r_mid = _compute_efc_eval_pt_3alphas(
                    efcid,
                    lo_next_alpha,
                    hi_next_alpha,
                    mid_alpha,
                    ne,
                    nf,
                    efc_D_in[worldid, efcid],
                    efc_frictionloss_in[worldid],
                    ctx_Jaref_in[worldid, efcid],
                    ctx_jv_in[worldid, efcid],
                )
                local_lo += r_lo
                local_hi += r_hi
                local_mid += r_mid
            local_combined = wp.mat33(
                local_lo[0],
                local_hi[0],
                local_mid[0],
                local_lo[1],
                local_hi[1],
                local_mid[1],
                local_lo[2],
                local_hi[2],
                local_mid[2],
            )
            combined_tile = wp.tile(local_combined, preserve_type=True)
            combined_sum = wp.tile_reduce(wp.add, combined_tile)
            result = combined_sum[0]
            gauss_lo, gauss_hi, gauss_mid = _eval_pt_3alphas(
                ctx_quad_gauss, lo_next_alpha, hi_next_alpha, mid_alpha
            )
            lo_next = gauss_lo + wp.vec3(result[0, 0], result[1, 0], result[2, 0])
            hi_next = gauss_hi + wp.vec3(result[0, 1], result[1, 1], result[2, 1])
            mid = gauss_mid + wp.vec3(result[0, 2], result[1, 2], result[2, 2])
            conv_lo = wp.abs(lo_next[1]) < gtol_accept and lo_next[0] < 0.0
            conv_hi = wp.abs(hi_next[1]) < gtol_accept and hi_next[0] < 0.0
            conv_mid = wp.abs(mid[1]) < gtol_accept and mid[0] < 0.0
            converged = conv_lo or conv_hi or conv_mid
            swap_lo = False
            swap_hi = False
            if converged:
                conv_pt = wp.vec3(types.MJ_MAXVAL, 0.0, 0.0)
                conv_alpha = float(0.0)
                if conv_lo and lo_next[0] < conv_pt[0]:
                    conv_pt = lo_next
                    conv_alpha = lo_next_alpha
                if conv_hi and hi_next[0] < conv_pt[0]:
                    conv_pt = hi_next
                    conv_alpha = hi_next_alpha
                if conv_mid and mid[0] < conv_pt[0]:
                    conv_pt = mid
                    conv_alpha = mid_alpha
                lo = conv_pt
                lo_alpha = conv_alpha
                hi = conv_pt
                hi_alpha = conv_alpha
            else:
                swap_lo_lo_next = _in_bracket(lo, lo_next)
                lo = wp.where(swap_lo_lo_next, lo_next, lo)
                lo_alpha = wp.where(swap_lo_lo_next, lo_next_alpha, lo_alpha)
                swap_lo_mid = _in_bracket(lo, mid)
                lo = wp.where(swap_lo_mid, mid, lo)
                lo_alpha = wp.where(swap_lo_mid, mid_alpha, lo_alpha)
                swap_lo_hi_next = _in_bracket(lo, hi_next)
                lo = wp.where(swap_lo_hi_next, hi_next, lo)
                lo_alpha = wp.where(swap_lo_hi_next, hi_next_alpha, lo_alpha)
                swap_lo = swap_lo_lo_next or swap_lo_mid or swap_lo_hi_next
                swap_hi_hi_next = _in_bracket(hi, hi_next) or (
                    hi[1] < 0.0 and hi_next[1] > 0.0
                )
                hi = wp.where(swap_hi_hi_next, hi_next, hi)
                hi_alpha = wp.where(swap_hi_hi_next, hi_next_alpha, hi_alpha)
                swap_hi_mid = _in_bracket(hi, mid)
                hi = wp.where(swap_hi_mid, mid, hi)
                hi_alpha = wp.where(swap_hi_mid, mid_alpha, hi_alpha)
                swap_hi_lo_next = _in_bracket(hi, lo_next)
                hi = wp.where(swap_hi_lo_next, lo_next, hi)
                hi_alpha = wp.where(swap_hi_lo_next, lo_next_alpha, hi_alpha)
                swap_hi = swap_hi_hi_next or swap_hi_mid or swap_hi_lo_next
            ls_done = converged or (not swap_lo and (not swap_hi))
            improved = lo[0] < 0.0 or hi[0] < 0.0
            lo_better = lo[0] < hi[0]
            best_alpha = wp.where(lo_better, lo_alpha, hi_alpha)
            best_delta = wp.where(lo_better, lo[0], hi[0])
            alpha = wp.where(improved, best_alpha, alpha)
            improvement = wp.where(improved, -best_delta, improvement)
            if ls_done:
                ls_converged = True
                break
    for dofid in range(tid, nv, wp.block_dim()):
        qacc_out[worldid, dofid] += alpha * ctx_search_in[worldid, dofid]
        efc_Ma_out[worldid, dofid] += alpha * ctx_mv_in[worldid, dofid]
    for efcid in range(tid, nefc, wp.block_dim()):
        ctx_Jaref_out[worldid, efcid] += alpha * ctx_jv_in[worldid, efcid]
    if tid == 0:
        ctx_improvement_out[worldid] = improvement
        ctx_alpha_out[worldid] = alpha
        ctx_ls_exhausted_out[worldid] = wp.abs(alpha) < noise_floor
        if not ls_converged:
            if bool(warn_overflow & OverflowType.LS_ITERATIONS):
                wp.printf(
                    "linesearch iterations limit reached - please increase ls_iterations beyond %u\nTo disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.LS_ITERATIONS (or = 0 for all)\n",
                    LS_ITERATIONS,
                )
            wp.atomic_or(overflow_out, worldid, wp.static(OverflowType.LS_ITERATIONS))
