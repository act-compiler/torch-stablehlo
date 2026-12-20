"""Indexing ops on empty tensors."""

import torch
import torch.nn.functional as F

from tests.harness import F32, Case, cases, randn


def none(*sizes, dtype=torch.int64):
    """Zero-valued indices of shape `sizes`, or an all-false mask for a bool `dtype`."""
    return torch.zeros(sizes, dtype=dtype)


def given(shape, *rest):
    """A random tensor of `shape` in the test dtype, then `rest`."""
    return lambda d: (randn(*shape).to(d), *rest)


# No indices, and the offsets of two empty bags
BAG = none(0), none(2)
CASES = [
    Case('take', torch.take, given((0, 5), none(0)), F32),
    Case('index_select', lambda x, i: x.index_select(0, i), given((4, 3), none(0)), F32),
    Case('nonzero', torch.nonzero, given((0, 5)), F32),
    # An all-false mask, and empty values
    Case(
        'bool_index_put',
        lambda x, m, v: x.index_put((m,), v),
        given((3, 5), none(3, dtype=torch.bool), randn(0, 5)),
        F32,
    ),
    Case(
        'masked_scatter',
        lambda x, m, v: x.masked_scatter(m, v),
        given((0, 5), none(0, 5, dtype=torch.bool), randn(0)),
        F32,
    ),
    Case('put', lambda x, i, v: x.put(i, v), given((3, 5), none(0), randn(0)), F32),
    Case('embedding_bag', lambda w, i, o: F.embedding_bag(i, w, o), given((0, 5), *BAG), F32),
    Case(
        'embedding_bag_max',
        lambda w, i, o: F.embedding_bag(i, w, o, mode='max'),
        given((0, 5), *BAG),
        F32,
    ),
    # A data-dependent output length
    Case(
        'repeat_interleave',
        lambda x, n: x.repeat_interleave(n, 0),
        given((0, 5), none(0)),
        F32,
    ),
    Case(
        'segment_reduce',
        lambda x, n: torch.segment_reduce(x, 'sum', lengths=n),
        given((0,), none(0)),
        F32,
    ),
    Case('unique', lambda x: torch.unique(x, return_counts=True), given((0,)), F32),
]


test_empty = cases(CASES)
