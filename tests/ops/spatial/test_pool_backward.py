"""Adaptive max pooling backward ops over a dynamic batch."""

import torch

from tests.harness import F32, Case, cases, inputs

# A dynamic batch
N = torch.export.Dim('n')
# Input and output sizes per spatial rank
INS = {2: (7, 5), 3: (5, 6, 4)}
OUTS = {2: [3, 2], 3: [3, 2, 2]}


def adaptive_grad(n):
    """`adaptive_max_pool<n>d_backward` of its forward op's indices."""

    def fn(gy, x):
        _, idx = getattr(torch.ops.aten, f'adaptive_max_pool{n}d')(x, OUTS[n])
        return getattr(torch.ops.aten, f'adaptive_max_pool{n}d_backward')(gy, x, idx)

    return fn


DYNAMIC = [
    Case(
        f'adaptive_max_pool{n}d_backward_dynamic',
        adaptive_grad(n),
        inputs((2, 3, *OUTS[n]), (2, 3, *INS[n])),
        dtypes,
        shapes=({0: N}, {0: N}),
    )
    for n, dtypes in ((2, (torch.float16,)), (3, F32))
]


test_pool_backward_dynamic = cases(DYNAMIC)
