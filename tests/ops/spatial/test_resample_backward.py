"""Upsampling and replication padding backward ops."""

import torch

from tests.harness import F32, Case, cases, inputs

# Dynamic batch and padded sizes
N, S = torch.export.Dim('n'), torch.export.Dim.DYNAMIC
# Output and input sizes per spatial rank
OUTS = {2: [9, 4], 3: [6, 7, 3]}
INS = {1: [5], 2: [5, 7], 3: [3, 4, 5]}


def upsample_case(op, n, label, *args, dtypes=F32, shapes=None):
    """`op`'s backward from `OUTS[n]` to `INS[n]` with its trailing `args`."""

    def fn(gy):
        back = getattr(torch.ops.aten, f'{op}_backward')
        return back(gy, OUTS[n], [gy.shape[0], 3, *INS[n]], *args)

    return Case(f'{op}_backward{label}', fn, inputs((2, 3, *OUTS[n])), dtypes, shapes=shapes)


def scales(n):
    """Explicit scale factors giving `OUTS[n]`."""
    return [(o + 0.5) / i for o, i in zip(OUTS[n], INS[n])]


def pad_case(n, label, padding, shapes=None):
    """`replication_pad<n>d_backward` of a gradient and an input of `INS[n]`."""

    def fn(gy, x):
        return getattr(torch.ops.aten, f'replication_pad{n}d_backward')(gy, x, padding)

    # `padding` lists the last dim's pair first.
    outs = [s + sum(padding[2 * j : 2 * j + 2]) for j, s in zip(range(n - 1, -1, -1), INS[n])]
    name = f'replication_pad{n}d_backward{label}'
    return Case(name, fn, inputs((2, 3, *outs), (2, 3, *INS[n])), F32, shapes=shapes)


CASES = [
    upsample_case('upsample_nearest2d', 2, '_scaled', *scales(2)),
    upsample_case('upsample_nearest3d', 3, ''),
    upsample_case('_upsample_nearest_exact2d', 2, ''),
    upsample_case('_upsample_nearest_exact3d', 3, ''),
    upsample_case('_upsample_bicubic2d_aa', 2, '_scaled', False, *scales(2)),
    upsample_case('_upsample_lanczos2d_aa', 2, '_corners', True),
    # Every spatial dim kept
    Case(
        'upsample_bicubic2d_backward_kept',
        lambda gy: torch.ops.aten.upsample_bicubic2d_backward(gy, [5, 7], [2, 3, 5, 7], False),
        inputs((2, 3, 5, 7)),
        F32,
    ),
    pad_case(3, '', [1, 2, 3, 0, 2, 1]),
]

DYNAMIC = [
    # The ops that torch.export supports with a dynamic batch
    upsample_case('upsample_nearest2d', 2, '_dynamic', dtypes=(torch.float16,), shapes=({0: N},)),
    upsample_case('_upsample_nearest_exact2d', 2, '_dynamic', shapes=({0: N},)),
    upsample_case('_upsample_bilinear2d_aa', 2, '_dynamic', False, shapes=({0: N},)),
    upsample_case('_upsample_lanczos2d_aa', 2, '_dynamic', False, shapes=({0: N},)),
    pad_case(1, '_dynamic', [1, 2], shapes=({0: N, 2: S},) * 2),
    pad_case(2, '_dynamic', [-1, 2, 1, -2], shapes=({0: N, 2: S, 3: S},) * 2),
    pad_case(3, '_dynamic', [1, 2, 3, 0, 2, 1], shapes=({0: N, 2: S, 4: S},) * 2),
]


test_resample_backward = cases(CASES)
test_resample_backward_dynamic = cases(DYNAMIC)
