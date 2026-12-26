"""Use one UnbindBackward for a packed attention projection's disjoint slices."""
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F
from uwlab_rl.rsl_rl.return_head_ppo import ReturnHeadPPO


def unpack(projected, count, width):
    # torch 2.11 _in_projection_packed's exact forward layout. An unbind has one
    # backward node for all slices; separate selects each zero-fill a full buffer.
    packed = projected.unflatten(-1, (count, width)).unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()
    return packed.unbind(0)


def attention(module, stock, query, key, value, key_padding_mask=None, need_weights=True,
              attn_mask=None, average_attn_weights=True, is_causal=False):
    if (key is not value or query.ndim != 3 or not module.batch_first or not module._qkv_same_embed_dim
            or key_padding_mask is not None or need_weights or attn_mask is not None or is_causal
            or module.bias_k is not None or module.bias_v is not None or module.add_zero_attn
            or not module.training or not torch.is_grad_enabled()):
        return stock(query, key, value, key_padding_mask, need_weights, attn_mask, average_attn_weights, is_causal)
    # Follow torch.nn.MultiheadAttention.forward and F.multi_head_attention_forward's
    # batch-first, unmasked SDPA path, including its sequence-major matrix multiplications.
    batch, target, width = query.shape
    source, heads, depth = key.size(1), module.num_heads, width // module.num_heads
    w, b = module.in_proj_weight, module.in_proj_bias
    if query is key:
        q, k, v = unpack(F.linear(query.transpose(1, 0), w, b), 3, width)
    else:
        wq, wkv = w.split([width, width * 2])
        bq, bkv = (None, None) if b is None else b.split([width, width * 2])
        q = F.linear(query.transpose(1, 0), wq, bq)
        k, v = unpack(F.linear(key.transpose(1, 0), wkv, bkv), 2, width)

    def split_heads(projected, length):
        return projected.view(length, batch * heads, depth).transpose(0, 1).view(batch, heads, length, depth)

    output = F.scaled_dot_product_attention(split_heads(q, target), split_heads(k, source),
                                             split_heads(v, source), None, module.dropout, False)
    output = output.permute(2, 0, 1, 3).contiguous().view(batch * target, width)
    output = F.linear(output, module.out_proj.weight, module.out_proj.bias)
    return output.view(target, batch, width).transpose(1, 0), None


@contextmanager
def variant(alg, name):
    """Temporarily install an attention variant on an existing algorithm."""
    with ExitStack() as stack:
        if name == "unbind":
            for module in alg._raw_actor.modules():
                if type(module) is torch.nn.MultiheadAttention:
                    stack.enter_context(patch.object(module, "forward", partial(attention, module, module.forward)))
        elif name != "stock":
            from .tiny import install
            install(stack, alg._raw_actor, name)
        yield


class PackedReturnHeadPPO(ReturnHeadPPO):
    def update(self):
        with variant(self, "unbind"):
            return super().update()
