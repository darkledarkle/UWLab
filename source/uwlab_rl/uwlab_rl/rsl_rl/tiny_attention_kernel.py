# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Float32 Triton attention for tiny sequences: 4 heads of width 16, one program per example and head, no atomics.

Imported only when the ``tiny_attention`` lever of :mod:`.attention_levers` is on; needs CUDA and Triton.
"""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _attention(
    Q,
    K,
    V,
    O,
    DO,
    DQ,
    DK,
    DV,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    batch, head = tl.program_id(0), tl.program_id(1)
    i, j, d = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, 16)
    q = tl.load(Q + batch * QS[0] + head * QS[1] + i[:, None] * QS[2] + d[None, :], i[:, None] < M, 0.0)
    k = tl.load(K + batch * KS[0] + head * KS[1] + j[:, None] * KS[2] + d[None, :], j[:, None] < N, 0.0)
    v = tl.load(V + batch * VS[0] + head * VS[1] + j[:, None] * VS[2] + d[None, :], j[:, None] < N, 0.0)
    scores = tl.sum(q[:, None, :] * k[None, :, :], 2) * 0.25
    scores = tl.where(j[None, :] < N, scores, -float("inf"))
    p = tl.exp(scores - tl.max(scores, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    oi = (batch * M + i[:, None]) * 64 + head * 16 + d[None, :]
    if BACKWARD:
        go = tl.load(
            DO + batch * GS[0] + head * GS[1] + i[:, None] * GS[2] + d[None, :] * GS[3], i[:, None] < M, 0.0
        )
        dp = tl.sum(go[:, None, :] * v[None, :, :], 2)
        ds = p * (dp - tl.sum(dp * p, 1)[:, None]) * 0.25
        if M == 11:
            dq = tl.dot(ds, k, input_precision="ieee")
        else:
            dq = tl.sum(ds[:, :, None] * k[None, :, :], 1)
        dk = tl.sum(ds[:, :, None] * q[:, None, :], 0)
        dv = tl.sum(p[:, :, None] * go[:, None, :], 0)
        oj = (batch * N + j[:, None]) * 64 + head * 16 + d[None, :]
        tl.store(DQ + oi, dq, i[:, None] < M)
        tl.store(DK + oj, dk, j[:, None] < N)
        tl.store(DV + oj, dv, j[:, None] < N)
    else:
        # Triton 3.6 recognizes the padded 16x16x16 multiply/reduce as a matmul and otherwise lowers it to TF32
        # irrespective of the torch flags.
        if M == 11:
            out = tl.dot(p, v, input_precision="ieee")
        else:
            out = tl.sum(p[:, :, None] * v[None, :, :], 1)
        tl.store(O + oi, out, i[:, None] < M)


def _output(x: torch.Tensor) -> torch.Tensor:
    """Uninitialized ``(batch, 4, tokens, 16)`` view of a ``(batch, tokens, 4, 16)`` buffer, as the kernel writes."""
    return torch.empty((x.size(0), x.size(2), 4, 16), dtype=x.dtype, device=x.device).transpose(1, 2)


def _launch(q, k, v, out, go, dq, dk, dv, backward: bool) -> None:
    m, n = q.size(2), k.size(2)
    _attention[(q.size(0), 4)](
        q,
        k,
        v,
        out,
        go,
        dq,
        dk,
        dv,
        q.stride(),
        k.stride(),
        v.stride(),
        go.stride(),
        m,
        n,
        triton.next_power_of_2(m),
        triton.next_power_of_2(n),
        backward,
        num_warps=4,
    )


class TinyAttention(torch.autograd.Function):
    """Unmasked scaled dot-product attention of ``(batch, 4, tokens, 16)`` float32 queries, keys and values."""

    failed: str | None = None
    """Set when the backward kernel failed once: the gradient then comes from PyTorch's attention instead."""

    @staticmethod
    def forward(ctx, q, k, v):
        dense = all(x.dtype == torch.float32 and x.stride(-1) == 1 for x in (q, k, v))
        if not dense or any(x.shape[1] != 4 or x.shape[3] != 16 for x in (q, k, v)):
            raise ValueError("TinyAttention needs float32 (batch, 4, tokens, 16) inputs, dense in the last axis")
        ctx.save_for_backward(q, k, v)
        out = _output(q)
        _launch(q, k, v, out, out, out, out, out, False)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v = ctx.saved_tensors
        if TinyAttention.failed is None:
            try:
                dq, dk, dv = map(_output, (q, k, v))
                _launch(q, k, v, dq, grad, dq, dk, dv, True)
                return dq, dk, dv
            except Exception as error:  # a memory layout of ``grad`` that does not compile: keep the update alive
                TinyAttention.failed = repr(error)
                print(
                    f"PPO_TINY_ATTENTION=false reason=the backward kernel failed, gradients now come from PyTorch's"
                    f" attention ({error!r})",
                    flush=True,
                )
        with torch.enable_grad():
            q, k, v = (x.detach().requires_grad_() for x in (q, k, v))
            return torch.autograd.grad(F.scaled_dot_product_attention(q, k, v), (q, k, v), grad)
