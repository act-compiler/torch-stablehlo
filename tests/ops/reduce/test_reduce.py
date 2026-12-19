"""Reductions: means, extrema, `all`, variances, and `hash_tensor`."""

import torch

from tests.harness import F32, Case, cases, inputs, xfail

# A dynamic dimension
S = torch.export.Dim('s')
# `S` at dim 0
ROWS = ({0: S},)


def rows(a):
    """The rows of `a` whose first element is positive: a data-dependent count."""
    return a[a[:, 0] > 0]


CASES = [
    Case('mean_dynamic_cols', lambda a: rows(a).mean(-1), inputs((8, 16)), F32),
    Case('all_dims', lambda a: (a > -2).all((0, 1)), inputs((4, 8, 16)), F32),
    Case('var_dynamic_half', lambda a: rows(a).var(0, correction=0.5), inputs((8, 16)), F32),
    # `_aminmax`, called directly
    Case('aminmax_legacy', lambda a: torch.ops.aten._aminmax(a), inputs((4, 8)), (torch.bfloat16,)),
    Case('aminmax_legacy_dim', lambda a: torch.ops.aten._aminmax(a, 1, True), inputs((4, 8)), F32),
    Case(
        'hash_tensor_mode',
        lambda x: torch.hash_tensor(x, mode=1),
        inputs((3, 4)),
        F32,
        xfail(NotImplementedError, 'ATen defines only mode 0 (xor_sum)'),
    ),
]


# Each over a dynamic dimension
DYNAMIC = [
    Case('argmax_all', lambda a: a.argmax(), inputs((8, 5)), F32, shapes=ROWS),
    Case('min_dim', lambda a: a.min(0), inputs((8, 5)), F32, shapes=ROWS),
    Case('std_mean', lambda a: torch.std_mean(a, 0), inputs((8, 5)), F32, shapes=ROWS),
]


test_reduce = cases(CASES)
test_reduce_dynamic = cases(DYNAMIC)
