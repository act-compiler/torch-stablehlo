"""SDPA over a dynamic length."""

import torch.nn.functional as F
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs

# Dynamic length and KV heads (twice as many query heads)
S, H = Dim('s', min=2), Dim('h', min=1, max=1024)
DYNAMIC = [
    Case(
        'sdpa_gqa',
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
        inputs((2, 8, 16, 32), (2, 4, 16, 32), (2, 4, 16, 32)),
        F32,
        shapes=({1: 2 * H, 2: S}, {1: H, 2: S}, {1: H, 2: S}),
    ),
]


test_attention_dynamic = cases(DYNAMIC)
