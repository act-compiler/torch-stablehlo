"""`view.dtype` to a smaller, an equal, and a larger element size."""

import torch

from tests.harness import F32, U8, Case, cases, inputs


def viewed(to, froms):
    """`x.view(to)` from each dtype of `froms`, with a last dim of 8."""
    name = f'view_{str(to)[6:]}'
    return Case(name, lambda x: x.view(to), inputs((4, 8)), froms)


CASES = [
    viewed(torch.uint8, F32),
    viewed(torch.float32, F32),
    viewed(torch.float4_e2m1fn_x2, U8),
    viewed(torch.int32, U8),
]


test_bitcast = cases(CASES)
