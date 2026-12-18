"""Native multi-head attention, and SDPA and multi-head attention over a dynamic length."""

import torch
import torch.nn.functional as F
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs, randint

# Embedding size and heads, then the projection weights and biases
E, NH = 8, 2
PROJ = ((3 * E, E), (3 * E,), (E, E), (E,))


def mha(q, k, v, *proj, mask=None, mask_type=None, **kw):
    return torch.ops.aten._native_multi_head_attention(
        q, k, v, E, NH, *proj, mask, mask_type=mask_type, **kw
    )


CASES = [
    Case(
        'native_mha_cross',
        lambda q, kv, *p: mha(q, kv, kv, *p, need_weights=True, average_attn_weights=False),
        inputs((2, 5, E), (2, 5, E), *PROJ),
        F32,
    ),
    Case(
        'native_mha_no_weights',
        lambda q, *p: mha(q, q, q, *p, need_weights=False),
        inputs((2, 5, E), *PROJ),
        F32,
    ),
    # Self-attention inputs, the projections, and a bool padding mask [b, t]
    Case(
        'native_mha_padding',
        lambda x, w, b, pw, pb, m: mha(x, x, x, w, b, pw, pb, mask=m, mask_type=1),
        lambda d: (*inputs((2, 5, E), *PROJ)(d), randint(0, 2, 2, 5, dtype=torch.bool)),
        (torch.float16,),
    ),
    Case(
        'transform_bias_rescale_qkv',
        lambda qkv, b: torch.ops.aten._transform_bias_rescale_qkv(qkv, b, NH),
        inputs((2, 5, 3 * E), (3 * E,)),
        F32,
    ),
]


# Dynamic length, KV heads (twice as many query heads), and batch
S, H = Dim('s', min=2), Dim('h', min=1, max=1024)
N = Dim('n', min=2)
DYNAMIC = [
    Case(
        'sdpa_gqa',
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
        inputs((2, 8, 16, 32), (2, 4, 16, 32), (2, 4, 16, 32)),
        F32,
        shapes=({1: 2 * H, 2: S}, {1: H, 2: S}, {1: H, 2: S}),
    ),
    Case(
        'native_mha_self',
        lambda x, *p: mha(x, x, x, *p),
        inputs((2, 5, E), *PROJ),
        F32,
        shapes=({0: N, 1: S}, None, None, None, None),
    ),
]


test_attention = cases(CASES)
test_attention_dynamic = cases(DYNAMIC)
