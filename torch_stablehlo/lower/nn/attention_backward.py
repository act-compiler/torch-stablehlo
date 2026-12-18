"""Fused attention backward ops: the SDPA math backend's gradient, with the forward op's masks."""

import functools
import math

import torch

from ...builder import opmath, shape_of, shlo, size, tensor_type
from .. import lowers
from ..lower_fun import autograd_gradient, lower_fun_opmath
from ..random.draws import dropout_mask
from .attention import EFFICIENT, SEQ_FIRST, VARIANT, causal_mask, causal_offset, schema_args
from .varlen import keys_cu, variant_masks

# Each backward op's forward op
FORWARD = {
    torch.ops.aten._scaled_dot_product_flash_attention_backward.default: (
        torch.ops.aten._scaled_dot_product_flash_attention.default
    ),
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward.default: (
        torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
    ),
    torch.ops.aten._scaled_dot_product_efficient_attention_backward.default: (
        torch.ops.aten._scaled_dot_product_efficient_attention.default
    ),
    torch.ops.aten._scaled_dot_product_cudnn_attention_backward.default: (
        torch.ops.aten._scaled_dot_product_cudnn_attention.default
    ),
    torch.ops.aten._scaled_dot_product_fused_attention_overrideable_backward.default: (
        torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default
    ),
    torch.ops.aten._flash_attention_backward.default: (
        torch.ops.aten._flash_attention_forward.default
    ),
    torch.ops.aten._efficient_attention_backward.default: (
        torch.ops.aten._efficient_attention_forward.default
    ),
}


def redrawn(B, args, sizes, dtype):
    """The forward op's dropout keep mask, redrawn from the RNG state that op returned."""
    words = [args.get('philox_seed', args.get('rng_state'))]
    if B.shape(words[0]) != [2]:
        words.append(args['philox_offset'])
    state = [
        shlo.BitcastConvertOp(tensor_type(B.shape(w), torch.uint64), B.v(w)).result for w in words
    ]
    if len(state) == 2:
        state = [shlo.ConcatenateOp([B.reshape(w, [1]) for w in state], 0).result]
    saved, B.rng = B.rng, state[0]
    keep = dropout_mask(B, sizes, args['dropout_p'], dtype)
    B.rng = saved
    return keep


def additive(mask, dtype):
    """Attention `mask` as an additive mask: a bool mask becomes 0 where kept, else -inf."""
    if mask.dtype != torch.bool:
        return mask
    return torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, -math.inf)


@lowers(*FORWARD)
def attention_backward(B, node, g, q, k, v, *inputs, **options):
    """The gradients of q, k, and v, and of any declared bias, which is zero without a bias."""
    args = schema_args(node)
    bias = next((args[n] for n in ('attn_mask', 'attn_bias', 'bias') if n in args), None)
    p, scale = args['dropout_p'], args['scale']
    forward = FORWARD[node.target]
    swap = forward in SEQ_FIRST

    # Heads before the sequence, and varlen tokens as one batch
    def turn(x):
        x = x[None] if x.dim() == 3 and swap else x
        return x.transpose(1, 2) if swap else x

    with_heads = [turn(x.meta['val']).shape for x in (q, k)]
    sizes = [*with_heads[0][:-1], with_heads[1][-2]]
    ss = [size(d) for d in sizes]
    if any(args.get(n) is not None for n in VARIANT):
        cq = args.get('cum_seq_q') or args.get('cu_seqlens_q')
        kept = variant_masks(B, args, ss, cq, None if cq is None else keys_cu(B, args, None))
    else:
        offset = causal_offset(B, forward, args, *ss[-2:])
        kept = [] if offset is None else [causal_mask(B, offset, ss[-2:])]
    # Dropout probability 1 keeps nothing and draws no bits.
    dropped = 0 < p < 1
    if dropped:
        kept.append(redrawn(B, args, ss, opmath(B.dtype(q))))
    fake = lambda n: q.meta['val'].new_empty(sizes[-n:], dtype=torch.bool)
    made = [(m, fake(len(shape_of(m)))) for m in kept]

    def back(g, q, k, v, bias, *kept):
        xs = [q, k, v] if bias is None else [q, k, v, additive(bias, q.dtype)]
        *kept, drop = kept if dropped else (*kept, None)

        def attend(q, k, v, *bias):
            masks = [*bias, *(additive(m, q.dtype) for m in kept)]
            mask = functools.reduce(torch.add, masks) if masks else None
            out, _ = torch.ops.aten._scaled_dot_product_attention_math(
                *map(turn, (q, k, v)), mask, p, False, drop, scale=scale, enable_gqa=True
            )
            return (out.transpose(1, 2) if swap else out).reshape(g.shape)

        if p == 1 and forward in EFFICIENT:
            # The kernel's rowsum(dO * out) is NaN, so dS is, and dV is 0.
            grads = [torch.full_like(x, math.nan) for x in xs]
            grads[2] = torch.zeros_like(v)
        elif p == 1:
            grads = [torch.zeros_like(x) for x in xs]
        else:
            grads = autograd_gradient(attend, xs, g)
        # PyTorch leaves a bias gradient without a bias undefined, so it is a 0-dim zero.
        return [*grads, g.new_zeros(())][: len(node.meta['val'])]

    return lower_fun_opmath(B, node, back, (g, q, k, v, bias), made)
