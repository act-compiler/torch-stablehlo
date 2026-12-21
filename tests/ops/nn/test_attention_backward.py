"""Attention backward ops after their forward ops.

The ops cover flash, efficient, CPU flash, and overrideable attention.
"""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs, xfail

# Heads-first query and key shapes
Q, KV = (2, 4, 12, 16), (2, 4, 20, 16)
# Sequence first, then packed by `CU`
SQ, SKV = (2, 12, 4, 16), (2, 20, 4, 16)
PQ, PKV = (12, 4, 16), (18, 4, 16)
CU = tuple(torch.tensor(c, dtype=torch.int32) for c in ((0, 5, 5, 12), (0, 6, 9, 18)))
# Request every gradient.
ALL = [True] * 4


def flash(g, q, k, v, p=0.0, causal=False):
    out = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, p, causal)
    return torch.ops.aten._scaled_dot_product_flash_attention_backward(
        g, q, k, v, *out[:6], p, causal, *out[6:8]
    )


def flash_cpu_scale(g, q, k, v, mask):
    out = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        q, k, v, 0.0, False, attn_mask=mask, scale=-0.5
    )
    return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
        g, q, k, v, *out, 0.0, False, attn_mask=mask, scale=-0.5
    )


def efficient(g, q, k, v, bias, p=0.0):
    """The efficient attention gradients, including the bias gradient."""
    out = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, bias, True, p, False)
    grads = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        g, q, k, v, bias, *out, p, ALL, False
    )
    return tuple(x for x in grads if x is not None)


def overrideable(g, q, k, v, bias):
    out = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(q, k, v, bias, 0.0)
    return torch.ops.aten._scaled_dot_product_fused_attention_overrideable_backward(
        g, q, k, v, bias, ALL, *out[:6], 0.0, False, *out[6:8]
    )


def flash_raw(g, q, k, v, cq=None, ck=None, causal=False, **window):
    out, lse, state, unused, _ = torch.ops.aten._flash_attention_forward(
        q, k, v, cq, ck, 12, 20, 0.0, causal, False, **window
    )
    return torch.ops.aten._flash_attention_backward(
        g, q, k, v, out, lse, cq, ck, 12, 20, 0.0, causal, state, unused, **window
    )


DENSE, BIASED = inputs(Q, Q, KV, KV), inputs(Q, Q, KV, KV, (2, 4, 12, 20))
CASES = [
    Case('flash_cpu_scale', flash_cpu_scale, BIASED, F32),
    Case('efficient_dropout_all', lambda *xs: efficient(*xs, p=1.0), BIASED, F32),
    Case('overrideable', overrideable, BIASED, F32),
    Case(
        'flash_raw_varlen',
        lambda *xs: flash_raw(*xs, causal=True),
        lambda d: (*inputs(PQ, PQ, PKV, PKV)(d), *CU),
        (torch.bfloat16,),
    ),
    Case(
        'flash_raw_window',
        lambda *xs: flash_raw(*xs, window_size_left=3, window_size_right=1),
        inputs(SQ, SQ, SKV, SKV),
        F32,
    ),
]
# Dynamic batch and length
N, S = Dim('n', min=2, max=1024), Dim('s', min=2)
DYNAMIC = [
    Case(
        'flash_causal',
        lambda *xs: flash(*xs, causal=True),
        DENSE,
        (torch.float16,),
        shapes=({0: N, 2: S}, {0: N, 2: S}, {0: N}, {0: N}),
    ),
    Case(
        'efficient_bias',
        efficient,
        BIASED,
        F32,
        shapes=({2: S}, {2: S}, None, None, {2: S}),
    ),
    Case(
        'flash_dropout',
        lambda *xs: flash(*xs, p=0.3),
        DENSE,
        F32,
        marks=xfail(NotImplementedError, '`rng_bit_generator` needs a static shape'),
        shapes=({0: N}, {0: N}, {0: N}, {0: N}),
    ),
]

test_attention_backward = cases(CASES)
test_attention_backward_dynamic = cases(DYNAMIC)
