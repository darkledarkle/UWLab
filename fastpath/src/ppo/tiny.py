"""Benchmark variants for the two unmasked FP32 attention shapes in MAPModel."""
from functools import lru_cache, partial
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def explicit(q, k, v):
    # bmm sees adjacent batch/head indices after packing each operand once.
    batch, heads, target, depth = q.shape
    def flat(x):
        return x.reshape(batch * heads, x.size(2), depth)
    scores = torch.bmm(flat(q), flat(k).transpose(1, 2)) * (depth ** -.5)
    return torch.bmm(scores.softmax(-1), flat(v)).view(batch, heads, target, depth)


def core(name, q, k, v):
    if name == "explicit":
        return explicit(q, k, v)
    if name == "tiny":
        from .tiny_kernel import TinyAttention
        return TinyAttention.apply(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)


def block(name, unbind, query, key, w, b, wo, bo):
    width = query.size(-1)
    def parts(projected, count):
        shaped = projected.unflatten(-1, (count, 4, 16))
        if name == "explicit":
            # Only one pack of the batch/head/sequence operands for the batched GEMMs.
            shaped = shaped.permute(2, 0, 3, 1, 4).contiguous()
        else:
            shaped = shaped.permute(2, 0, 3, 1, 4)
        return shaped.unbind(0) if unbind else tuple(shaped[i] for i in range(count))
    if query is key:
        q, k, v = parts(F.linear(query, w, b), 3)
    else:
        wq, wkv = w.split([width, width*2])
        bq, bkv = b.split([width, width*2])
        q = F.linear(query, wq, bq).unflatten(-1, (4, 16)).transpose(1, 2)
        k, v = parts(F.linear(key, wkv, bkv), 2)
    output = core(name, q, k, v).transpose(1, 2).reshape(query.shape)
    return F.linear(output, wo, bo)


@lru_cache(None)
def compiled_block():
    return torch.compile(block, dynamic=False, fullgraph=True)


def forward(name, unbind, m, stock, query, key, value, key_padding_mask=None, need_weights=True,
            attn_mask=None, average_attn_weights=True, is_causal=False):
    if (not m.training or not torch.is_grad_enabled() or not m.batch_first or not m._qkv_same_embed_dim
            or query.ndim != 3 or key is not value or query.dtype != torch.float32
            or key.dtype != query.dtype or torch.is_autocast_enabled(query.device.type)
            or (name == "tiny" and not query.is_cuda)
            or (query.size(1), key.size(1)) not in ((4, 64), (11, 11))
            or m.embed_dim != 64 or m.num_heads != 4 or m.dropout or m.add_zero_attn or m.bias_k is not None
            or m.bias_v is not None or m.in_proj_bias is None or attn_mask is not None
            or key_padding_mask is not None or need_weights or is_causal):
        return stock(query, key, value, key_padding_mask, need_weights, attn_mask, average_attn_weights, is_causal)
    fn = compiled_block() if name == "compiled" else block
    return fn("explicit" if name == "compiled" else name, unbind, query, key, m.in_proj_weight,
              m.in_proj_bias, m.out_proj.weight, m.out_proj.bias), None


def install(stack, actor, name):
    names = name.split("+")
    selected = [n for n in names if n != "unbind"]
    if len(selected) != 1 or selected[0] not in ("math", "explicit", "compiled", "layout", "tiny"):
        raise ValueError(f"Unknown attention variant {name}")
    method, unbind = selected[0], "unbind" in names
    if method == "math":
        stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        if unbind:
            from .packed import variant
            from types import SimpleNamespace
            stack.enter_context(variant(SimpleNamespace(_raw_actor=actor), "unbind"))
        return
    for module in actor.modules():
        if type(module) is torch.nn.MultiheadAttention:
            stack.enter_context(patch.object(module, "forward", partial(forward, method, unbind, module, module.forward)))
