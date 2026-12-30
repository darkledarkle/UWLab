# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in faster attention inside the PPO update, for actors built on ``nn.MultiheadAttention``.

Two independent levers, both off unless :func:`ppo_attention_levers` is entered with them:

* ``packed_projections``: split the packed query/key/value projection with one ``unbind``. Stock PyTorch takes
  the projections out as separate slices, and in the backward pass each slice zero-fills a buffer of the packed
  size. The forward values and the gradients are bit-identical to stock.
* ``tiny_attention``: a float32 Triton kernel (:mod:`.tiny_attention_kernel`) for the two attention shapes of
  :class:`~.map_model.MAPModel` at its default sizes: 4 queries over 64 patch tokens, and 11-token self-attention,
  both 64 wide with 4 heads. Stock sends them through PyTorch's general attention backend, whose per-call overhead
  dominates at these sizes. Not bit-identical: it differs from stock by about as much as stock changes when its
  attention backend is switched.

With both, the calls the kernel covers use the kernel with the single-``unbind`` split, and the remaining calls use
the packed-projection path. Either lever replaces a layer's ``forward`` only for the duration of ``alg.update()``
and only for calls that match the training call exactly (batch-first, no masks, ``need_weights=False``, training
mode, gradients on); every other call runs the stock layer. Nothing is saved in checkpoints.
"""

from __future__ import annotations

import os
import torch
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

from torch.nn import functional as F

PACKED = "PPO_PACKED_PROJECTIONS"
TINY = "PPO_TINY_ATTENTION"
TINY_SHAPES = ((4, 64), (11, 11))
"""(query tokens, key tokens) the kernel is written for."""
TINY_WIDTH, TINY_HEADS = 64, 4


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _off(lever: str, reason: str) -> None:
    print(f"{lever}=false reason={reason} rank={_rank()}", flush=True)


def _unpack(projected: torch.Tensor, count: int, width: int):
    # torch 2.11 ``_in_projection_packed``'s exact forward layout. An unbind has one backward node for all slices.
    packed = projected.unflatten(-1, (count, width)).unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()
    return packed.unbind(0)


def _plain(module, key, value, key_padding_mask, need_weights, attn_mask, is_causal) -> bool:
    """The unmasked batch-first training call both levers are written for."""
    return (
        key is value
        and module.batch_first
        and module._qkv_same_embed_dim
        and key_padding_mask is None
        and not need_weights
        and attn_mask is None
        and not is_causal
        and module.bias_k is None
        and module.bias_v is None
        and not module.add_zero_attn
        and module.training
        and torch.is_grad_enabled()
    )


def packed_attention(
    calls,
    module,
    stock,
    query,
    key,
    value,
    key_padding_mask=None,
    need_weights=True,
    attn_mask=None,
    average_attn_weights=True,
    is_causal=False,
):
    """``nn.MultiheadAttention.forward`` with the packed projection split by one ``unbind``; else ``stock``."""
    if query.ndim != 3 or not _plain(module, key, value, key_padding_mask, need_weights, attn_mask, is_causal):
        calls["stock"] += 1
        return stock(query, key, value, key_padding_mask, need_weights, attn_mask, average_attn_weights, is_causal)
    calls["packed"] += 1
    # Follow torch.nn.MultiheadAttention.forward and F.multi_head_attention_forward's batch-first, unmasked SDPA
    # path, including its sequence-major matrix multiplications.
    batch, target, width = query.shape
    source, heads, depth = key.size(1), module.num_heads, width // module.num_heads
    w, b = module.in_proj_weight, module.in_proj_bias
    if query is key:
        q, k, v = _unpack(F.linear(query.transpose(1, 0), w, b), 3, width)
    else:
        wq, wkv = w.split([width, width * 2])
        bq, bkv = (None, None) if b is None else b.split([width, width * 2])
        q = F.linear(query.transpose(1, 0), wq, bq)
        k, v = _unpack(F.linear(key.transpose(1, 0), wkv, bkv), 2, width)

    def split_heads(projected, length):
        return projected.view(length, batch * heads, depth).transpose(0, 1).view(batch, heads, length, depth)

    dropout = module.dropout  # the module is in training mode here
    output = F.scaled_dot_product_attention(
        split_heads(q, target), split_heads(k, source), split_heads(v, source), None, dropout, False
    )
    output = output.permute(2, 0, 1, 3).contiguous().view(batch * target, width)
    output = F.linear(output, module.out_proj.weight, module.out_proj.bias)
    return output.view(target, batch, width).transpose(1, 0), None


def _counted_stock(calls, stock, *args, **kwargs):
    calls["stock"] += 1
    return stock(*args, **kwargs)


def _tiny_block(unbind: bool, query, key, w, b, wo, bo):
    """Projection, the kernel and the output projection for one layer, batch-first throughout."""
    from .tiny_attention_kernel import TinyAttention

    width, heads, depth = TINY_WIDTH, TINY_HEADS, TINY_WIDTH // TINY_HEADS

    def parts(projected, count):
        shaped = projected.unflatten(-1, (count, heads, depth)).permute(2, 0, 3, 1, 4)
        return shaped.unbind(0) if unbind else tuple(shaped[i] for i in range(count))

    if query is key:
        q, k, v = parts(F.linear(query, w, b), 3)
    else:
        wq, wkv = w.split([width, width * 2])
        bq, bkv = b.split([width, width * 2])
        q = F.linear(query, wq, bq).unflatten(-1, (heads, depth)).transpose(1, 2)
        k, v = parts(F.linear(key, wkv, bkv), 2)
    output = TinyAttention.apply(q, k, v).transpose(1, 2).reshape(query.shape)
    return F.linear(output, wo, bo)


def _tiny_layer(module) -> bool:
    return (
        module.embed_dim == TINY_WIDTH
        and module.num_heads == TINY_HEADS
        and not module.dropout
        and module.in_proj_bias is not None
    )


def tiny_attention(
    state,
    unbind,
    module,
    stock,
    query,
    key,
    value,
    key_padding_mask=None,
    need_weights=True,
    attn_mask=None,
    average_attn_weights=True,
    is_causal=False,
):
    """``nn.MultiheadAttention.forward`` through the tiny kernel for its shapes; else ``stock``.

    ``state`` is the :class:`_Levers` that owns the patch: a kernel failure turns the lever off there and this and
    all later calls run ``stock``.
    """
    if (
        state.tiny_failed
        or query.ndim != 3
        or not _plain(module, key, value, key_padding_mask, need_weights, attn_mask, is_causal)
        or not _tiny_layer(module)
        or not query.is_cuda
        or query.dtype != torch.float32
        or key.dtype != torch.float32
        or torch.is_autocast_enabled(query.device.type)
        or (query.size(1), key.size(1)) not in TINY_SHAPES
    ):
        return stock(query, key, value, key_padding_mask, need_weights, attn_mask, average_attn_weights, is_causal)
    try:
        output = _tiny_block(
            unbind, query, key, module.in_proj_weight, module.in_proj_bias, module.out_proj.weight, module.out_proj.bias
        )
    except Exception as error:  # the kernel compiles per memory layout: one unseen at the start-up check can fail
        state.tiny_failed = True
        _off(TINY, f"the kernel failed in the update, running stock attention ({error!r})")
        return stock(query, key, value, key_padding_mask, need_weights, attn_mask, average_attn_weights, is_causal)
    state.calls["tiny"] += 1
    return output, None


def _attention_layers(actor) -> list:
    return [
        m
        for m in actor.modules()
        if type(m) is torch.nn.MultiheadAttention
        and m.batch_first
        and m._qkv_same_embed_dim
        and m.bias_k is None
        and m.bias_v is None
        and not m.add_zero_attn
    ]


def _kernel_check(layer, device) -> str | None:
    """Compile the kernel for both shapes and compare it with the stock layer; a reason on failure, else None.

    Uses its own random generator and ``autograd.grad``, so neither the global random state nor any ``.grad`` moves.
    """
    try:
        import triton  # noqa: F401
    except Exception as error:
        return f"Triton cannot be imported ({error!r})"
    generator = torch.Generator(device=device).manual_seed(0)
    was_training = layer.training
    layer.train()
    try:
        with torch.enable_grad(), torch.autocast(torch.device(device).type, enabled=False):
            for target, source in TINY_SHAPES:
                key = torch.randn(3, source, TINY_WIDTH, generator=generator, device=device).requires_grad_()
                query = (
                    key
                    if target == source
                    else torch.randn(3, target, TINY_WIDTH, generator=generator, device=device).requires_grad_()
                )
                inputs = (key,) if query is key else (query, key)
                weights = torch.randn(3, target, TINY_WIDTH, generator=generator, device=device)
                expected = layer(query, key, key, need_weights=False)[0]
                expected_grads = torch.autograd.grad((expected * weights).sum(), inputs)
                for unbind in (False, True):
                    output = _tiny_block(
                        unbind,
                        query,
                        key,
                        layer.in_proj_weight,
                        layer.in_proj_bias,
                        layer.out_proj.weight,
                        layer.out_proj.bias,
                    )
                    grads = torch.autograd.grad((output * weights).sum(), inputs)
                    for name, got, want in (("output", output, expected), *zip(("grad",) * 2, grads, expected_grads)):
                        got, want = got.detach(), want.detach()
                        error = float((got - want).abs().max() / want.abs().max().clamp_min(1e-12))
                        if not error < 1e-3:  # also catches NaN
                            return f"the kernel's {name} differs from stock by {error:.2e} for shape {target}x{source}"
    except Exception as error:
        return f"the kernel did not compile or run ({error!r})"
    finally:
        layer.train(was_training)
    return None


class _Levers:
    """Which layers each lever replaces, and the counts of attention calls by the path they took."""

    def __init__(self, alg, packed: bool, tiny: bool):
        self.alg = alg
        self.packed_layers: list = []
        self.tiny_layers: list = []
        self.tiny_failed = False
        self.calls = {"packed": 0, "tiny": 0, "stock": 0}
        self.updates = 0
        self.requested = {PACKED: packed, TINY: tiny}
        for lever, wanted in self.requested.items():
            if not wanted:
                _off(lever, "not requested")
        if not (packed or tiny):
            return
        actor = getattr(alg, "_raw_actor", None)
        common = None
        if actor is None:
            common = "the algorithm has no _raw_actor"
        elif alg.actor is not actor:
            common = "the actor is compiled (torch_compile_mode), so its layers cannot be replaced per update"
        elif getattr(alg, "use_cuda_graph", False):
            common = "the update is replayed from a CUDA graph"
        layers = [] if common else _attention_layers(actor)
        if not common and not layers:
            common = "the actor has no batch-first nn.MultiheadAttention layer with a packed projection"
        if common:
            for lever, wanted in self.requested.items():
                if wanted:
                    _off(lever, common)
            return
        if packed:
            self.packed_layers = layers
            print(f"{PACKED}=true layers={len(layers)} rank={_rank()}", flush=True)
        if tiny:
            candidates = [m for m in layers if _tiny_layer(m)]
            device = torch.device(alg.device)
            reason = None
            if device.type != "cuda":
                reason = f"the kernel needs CUDA, the update runs on {device.type}"
            elif getattr(alg, "use_mixed_precision", False):
                reason = "the update runs under mixed precision and the kernel is float32"
            elif not candidates:
                reason = f"no attention layer is {TINY_WIDTH} wide with {TINY_HEADS} heads, a bias and no dropout"
            else:
                reason = _kernel_check(candidates[0], device)
            if reason:
                _off(TINY, reason)
            else:
                self.tiny_layers = candidates
                print(f"{TINY}=true layers={len(candidates)} of {len(layers)} rank={_rank()}", flush=True)

    @property
    def active(self) -> bool:
        return bool(self.packed_layers or self.tiny_layers)

    def update(self, stock_update):
        """``alg.update()`` with the layers' ``forward`` replaced for its duration."""
        with ExitStack() as stack:
            for layer in {*self.packed_layers, *self.tiny_layers}:
                if layer in self.packed_layers:
                    forward = partial(packed_attention, self.calls, layer, layer.forward)
                else:
                    forward = partial(_counted_stock, self.calls, layer.forward)
                if layer in self.tiny_layers:
                    forward = partial(tiny_attention, self, bool(self.packed_layers), layer, forward)
                stack.enter_context(patch.object(layer, "forward", forward))
            result = stock_update()
        self.updates += 1
        if self.updates == 1:
            self.report()
        return result

    def report(self) -> None:
        """After the first update: how many attention calls each path took, and a lever that took none is off."""
        detail = " ".join(f"{key}={value}" for key, value in self.calls.items())
        print(f"PPO_ATTENTION_CALLS update=1 {detail} rank={_rank()}", flush=True)
        if self.packed_layers and not self.tiny_layers and not self.calls["packed"]:
            _off(PACKED, "no attention call in the first update matched the unmasked batch-first training call")
        if self.tiny_layers and not self.tiny_failed and not self.calls["tiny"]:
            _off(TINY, f"no attention call in the first update had a kernel shape {TINY_SHAPES} in float32")


@contextmanager
def ppo_attention_levers(alg, packed_projections: bool = False, tiny_attention: bool = False):
    """Run ``alg.update()`` with the requested attention levers for the duration of the scope.

    Prints one line per lever: ``PPO_PACKED_PROJECTIONS=true`` / ``PPO_TINY_ATTENTION=true``, or ``=false
    reason=...`` when the lever is not requested or cannot apply (compiled actor, no matching layer, no CUDA, mixed
    precision, a kernel that does not compile or disagrees with the stock layer). A lever that is off leaves the
    algorithm untouched. After the first update ``PPO_ATTENTION_CALLS`` gives the number of attention calls that
    took each path, and a lever that took none is reported ``=false``.

    Args:
        alg: An RSL-RL ``PPO`` (or subclass) instance, after any checkpoint is loaded.
        packed_projections: Bit-identical single-``unbind`` split of the packed projection.
        tiny_attention: The float32 Triton kernel for the 4x64 and 11x11 attention shapes.
    """
    levers = _Levers(alg, packed_projections, tiny_attention)
    if not levers.active:
        yield levers
        return
    with patch.object(alg, "update", partial(levers.update, alg.update)):
        yield levers
