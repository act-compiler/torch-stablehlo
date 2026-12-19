"""Indexing ops on empty tensors."""

import torch

from tests.harness import F32, Case, cases, randn


def none(*sizes):
    """Zero-valued indices of shape `sizes`."""
    return torch.zeros(sizes, dtype=torch.int64)


def given(shape, *rest):
    """A random tensor of `shape` in the test dtype, then `rest`."""
    return lambda d: (randn(*shape).to(d), *rest)


CASES = [
    Case('index_select', lambda x, i: x.index_select(0, i), given((4, 3), none(0)), F32),
    Case('put', lambda x, i, v: x.put(i, v), given((3, 5), none(0), randn(0)), F32),
]


test_empty = cases(CASES)
