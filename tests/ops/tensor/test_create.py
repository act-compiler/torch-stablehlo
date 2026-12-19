"""Factories: ranges, windows, `linspace`, `logspace`, fills, triangle indices, and `resize`."""

import torch

from tests.harness import F32, Case, cases, inputs, xfail

X = (8, 16)
# A dynamic dimension
S = torch.export.Dim('s')


def factory(name, fn, dtypes=F32):
    """A case of `fn(dtype)`, whose single input carries only the test dtype."""
    return Case(name, lambda x: fn(x.dtype), lambda d: (torch.zeros(1, dtype=d),), dtypes)


CASES = [
    factory('range_step', lambda d: torch.ops.aten.range.step(1, 4, 0.5, dtype=d)),
    factory(
        'range',
        lambda d: torch.ops.aten.range.default(1, 6, dtype=d),
        (torch.float16, torch.int64),
    ),
    factory('bartlett', lambda d: (torch.bartlett_window(8, dtype=d), torch.bartlett_window(1))),
    factory('bartlett_symmetric', lambda d: torch.bartlett_window(7, False, dtype=d)),
    factory('blackman', lambda d: torch.blackman_window(8, dtype=d)),
    factory('blackman_symmetric', lambda d: torch.blackman_window(7, False, dtype=d)),
    factory('hamming', lambda d: torch.hamming_window(8, dtype=d)),
    factory('hamming_symmetric', lambda d: torch.hamming_window(7, False, dtype=d)),
    factory('hamming_alpha', lambda d: torch.hamming_window(8, True, 0.5, dtype=d)),
    factory('hamming_alpha_beta', lambda d: torch.hamming_window(7, False, 0.5, 0.4, dtype=d)),
    factory('kaiser', lambda d: torch.kaiser_window(8, dtype=d), (torch.float16,)),
    factory('kaiser_symmetric', lambda d: torch.kaiser_window(7, False, dtype=d)),
    factory('kaiser_beta', lambda d: torch.kaiser_window(7, False, 5.0, dtype=d)),
    factory(
        'logspace_complex',
        lambda d: torch.logspace(1 + 1j, 2 - 0.5j, 5, 2.0, dtype=d),
        (torch.complex128,),
    ),
    # A single complex point from tensor endpoints
    Case(
        'linspace_one_complex',
        lambda s, e: torch.linspace(s, e, 1, dtype=torch.complex64),
        lambda d: (torch.tensor(0.5, dtype=d), torch.tensor(1.0, dtype=d)),
        F32,
    ),
    Case(
        'resize_static',
        lambda x: (torch.ops.aten.resize(x, [2, 3]), torch.ops.aten.resize(x, [5, 5])),
        inputs((4, 4)),
        F32,
    ),
    Case(
        'resize_strided',
        lambda x: torch.ops.aten.resize(x[:, ::2], [2, 3]),
        inputs((4, 6)),
        F32,
        xfail(NotImplementedError, 'a strided view has no storage order to resize'),
    ),
    Case('set', lambda x: torch.ops.aten.set.default(x), inputs((4, 6)), (torch.bfloat16,)),
    Case(
        'new_zeros_with_same_feature_meta',
        lambda x, y: torch.ops.aten._new_zeros_with_same_feature_meta(x, y, self_num_batch_dims=1),
        inputs((3, 4, 6), (4, 6)),
        (torch.float16,),
    ),
    # Lower and upper triangle indices, at a positive and a negative offset
    Case(
        'tril_triu_indices',
        lambda x: (
            torch.tril_indices(4, 5, 1),
            torch.triu_indices(4, 5, 1),
            torch.tril_indices(5, 3, -1),
            torch.triu_indices(5, 3, -1),
        ),
        inputs((1,)),
        F32,
    ),
]


def size_fill(name, value):
    """A `full` of `value(a)`, an expression in the dynamic dim 1 of `a`."""
    return Case(name, lambda a: torch.full((3,), value(a)), inputs(X), F32, shapes=({1: S},))


DYNAMIC = [
    size_fill('full_size_mod', lambda a: a.shape[1] % 3),
    size_fill('full_size_shift', lambda a: 1 << a.shape[1]),
    size_fill('full_size_or', lambda a: a.shape[1] | 3),
    size_fill('full_size_max', lambda a: torch.sym_max(a.shape[1], 12)),
    size_fill('full_size_min', lambda a: torch.sym_min(a.shape[1], 12)),
    Case('arange_size', lambda a: torch.arange(a.shape[1]), inputs(X), F32, shapes=({1: S},)),
    Case(
        'resize_to_static',
        lambda a: torch.ops.aten.resize(a, [3, 5]),
        inputs(X),
        F32,
        shapes=({1: S},),
    ),
    Case(
        'resize_from_static',
        lambda x, a: torch.ops.aten.resize(x, [a.shape[1] + 24, 1]),
        inputs((4, 6), X),
        F32,
        shapes=(None, {1: S}),
    ),
]


test_create = cases(CASES)
test_create_dynamic = cases(DYNAMIC)
