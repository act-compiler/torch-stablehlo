"""A 0-dim gather index."""

import torch

from tests.harness import F32, Case, cases

CASES = [
    Case(
        'gather_at_scalar',
        lambda x, i: x.gather(0, i),
        lambda d: (torch.ones((4,), dtype=d), torch.zeros((), dtype=torch.int64)),
        F32,
    ),
]


test_scatter = cases(CASES)
