"""Binary search of a scalar in a sorted sequence, and `topk` of a 0-dim tensor."""

import torch

from tests.harness import F32, I64_ONLY, Case, cases, randn


def sequence(d):
    """Sorted random rows in the test dtype."""
    return (randn(5, 8).to(d).sort(-1).values,)


CASES = [
    Case('searchsorted_scalar', lambda s: torch.searchsorted(s[1], 0.5), sequence, I64_ONLY),
    Case('bucketize_scalar', lambda s: torch.bucketize(0.5, s[1]), sequence, F32),
    Case('topk_scalar', lambda x: torch.topk(x, 1), lambda d: (torch.tensor(0.5, dtype=d),), F32),
]


test_sort = cases(CASES)
