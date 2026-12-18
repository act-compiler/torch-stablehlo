"""Backward ops of embedding bags, `segment_reduce`, and `masked_scatter`."""

import pytest
import torch
from torch.export import Dim

from tests.harness import F32, Case, Fn, cases, randint, randn, run_on_device

# Indices, their bags, and the bags' offsets and sizes, with the second bag empty
INDICES, BAGS = torch.tensor([1, 4, 4, 9, 0, 2, 7]), torch.tensor([0, 0, 2, 2, 2, 3, 3])
OFFSETS, SIZES = torch.tensor([0, 2, 2, 5]), torch.tensor([2, 0, 3, 2])
WEIGHT = (10, 8)
B, I = Dim('b', min=2), Dim('i', min=2)


def bag(mode, freq=False, pad=-1, sparse=False):
    """`_embedding_bag_backward` of a `WEIGHT`-shaped weight, with or without per-sample weights."""
    op = torch.ops.aten._embedding_bag_backward
    tail = (WEIGHT[0], freq, mode, sparse)
    return lambda g, i, o, b, s, m, w=None: op(g, i, o, b, s, m, *tail, w, pad)


def grads(*rest):
    """The output gradient of 4 bags, then `rest`."""
    return lambda d: (randn(4, 8).to(d), *rest)


# Each bag's max index per feature
MAX_INDICES = randint(0, 10, 4, 8)
BAG_ARGS = (INDICES, OFFSETS, BAGS, SIZES, MAX_INDICES)
BAG = [
    Case('bag_sum', bag(0, True), grads(*BAG_ARGS), F32),
    Case('bag_max', bag(2, pad=4), grads(*BAG_ARGS), F32),
    Case(
        'bag_max_last_offset',
        bag(2),
        grads(
            INDICES, torch.tensor([0, 2, 2, 5, 7]), BAGS, torch.tensor([2, 0, 3, 2, 0]), MAX_INDICES
        ),
        F32,
    ),
    Case(
        'bag_dense',
        lambda g, i, b, s, m: torch.ops.aten._embedding_bag_dense_backward(
            g, i, b, s, m, WEIGHT[0], False, 1, None, -1
        ),
        grads(INDICES, BAGS, SIZES, MAX_INDICES),
        (torch.float16,),
    ),
    Case(
        'bag_max_dynamic',
        bag(2),
        grads(*BAG_ARGS),
        F32,
        shapes=({0: B}, {0: I}, {0: B}, {0: I}, {0: B}, {0: B}),
    ),
    Case(
        'bag_weights_dynamic',
        lambda g, w, i, o, b: torch.ops.aten._embedding_bag_per_sample_weights_backward(
            g, w, i, o, b, 0, -1
        ),
        lambda d: (randn(4, 8).to(d), randn(*WEIGHT).to(d), INDICES, OFFSETS, BAGS),
        F32,
        shapes=({0: B}, None, {0: I}, {0: B}, {0: I}),
    ),
]


def segment(reduce, axis=0, initial=None):
    """`_segment_reduce_backward` with `lengths`."""
    op = torch.ops.aten._segment_reduce_backward
    return lambda g, y, x, at: op(g, y, x, reduce, axis=axis, initial=initial, lengths=at)


def spans(y, x, at):
    """The output gradient, the output, the input, and the lengths `at`."""
    return lambda d: (randn(*y).to(d), randn(*y, 1)[..., 0].to(d), randn(*x).to(d), at)


LENGTHS = spans((4, 5), (9, 5), torch.tensor([3, 0, 4, 2]))
SEGMENT = [
    *(Case(f'segment_{r}', segment(r), LENGTHS, F32) for r in ('sum', 'prod')),
    Case(
        'segment_axis',
        segment('prod', axis=1, initial=2.0),
        spans((2, 4), (2, 9), torch.tensor([[3, 0, 4, 2], [1, 5, 1, 2]])),
        F32,
    ),
    Case('segment_none', segment('sum'), spans((0, 5), (0, 5), INDICES[:0]), F32),
    Case('segment_dynamic', segment('max'), LENGTHS, F32, shapes=(None, None, {0: I}, None)),
    Case(
        'segment_reduce_dynamic',
        lambda x, n: torch.ops.aten.segment_reduce(x, 'max', lengths=n, axis=0),
        lambda d: (randn(9, 5).to(d), torch.tensor([3, 0, 4, 2])),
        F32,
        shapes=({0: I}, None),
    ),
]

MASKED = [
    Case(
        'masked_scatter_dynamic',
        lambda g, m, src: torch.ops.aten.masked_scatter_backward(g, m, src.shape),
        lambda d: (randn(4, 8).to(d), randint(0, 2, 4, 8, dtype=torch.bool), randn(5, 8).to(d)),
        (torch.float16,),
        shapes=({0: B}, {0: B}, {0: I}),
    ),
]


test_backward = cases([*BAG, *SEGMENT, *MASKED])


def test_sparse_unsupported():
    with pytest.raises(NotImplementedError, match='backward.default with sparse=True'):
        run_on_device(Fn(bag(0, sparse=True)).eval(), grads(*BAG_ARGS)(torch.float32))
