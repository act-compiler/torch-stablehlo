"""Pads, view copies, ops `torch.export` rejects, and shape ops over dynamic dimensions."""

import torch
import torch.nn.functional as F

from tests.harness import F32, Case, cases, inputs, xfail

P3 = (2, 3, 4, 5, 6)
# A dynamic dimension of at least 5, at dim 1
S = torch.export.Dim('s', min=5)
SEQ = ({1: S},)
# A dynamic batch size
N = torch.export.Dim('n')

CASES = [
    # Pads
    Case(
        'reflection_pad3d',
        lambda x: F.pad(x, (1, 2, 2, 1, 1, 1), mode='reflect'),
        inputs(P3),
        F32,
    ),
    Case(
        'replication_pad3d',
        lambda x: F.pad(x, (1, 2, 2, 1, 1, 1), mode='replicate'),
        inputs(P3),
        F32,
    ),
    Case(
        'reflection_pad_crop',
        lambda x: F.pad(x, (-2, 1, 1, -3), mode='reflect'),
        inputs((2, 4, 8, 8)),
        F32,
    ),
    Case('flip_scalar', lambda x: x.flip(0), lambda d: (torch.ones((), dtype=d),), F32),
    # Copies of views
    Case('detach_copy', lambda x: torch.ops.aten.detach_copy(x), inputs((4, 6)), F32),
    Case('reshape_copy', lambda x: torch.ops.aten._reshape_copy(x, [6, 4]), inputs((4, 6)), F32),
    Case(
        'reshape_alias_copy',
        lambda x: torch.ops.aten._reshape_alias_copy(x, [6, 4], [4, 1]),
        inputs((4, 6)),
        F32,
    ),
    Case(
        'select_copy',
        lambda x: torch.ops.aten.select_copy(x, 1, -2),
        inputs((4, 6)),
        (torch.float16,),
    ),
    Case(
        'slice_copy',
        lambda x: torch.ops.aten.slice_copy(x, 1, 1, 5, 2),
        inputs((4, 6)),
        (torch.bfloat16,),
    ),
    Case('split_copy', lambda x: torch.ops.aten.split_copy(x, 4, 1), inputs((4, 6)), F32),
    Case(
        'set_source',
        lambda x, y: torch.ops.aten.set.source_Tensor(x, y),
        inputs((0,), (4, 6)),
        (torch.float16,),
    ),
]
# Ops `torch.export` rejects
UNSUPPORTED = [
    Case(
        'slice_inverse',
        lambda x, y: torch.ops.aten.slice_inverse(x, y, 0, 0, 2),
        inputs((2, 6), (4, 6)),
        F32,
        xfail(AssertionError, 'torch.export rejects a view op with two tensor arguments'),
    ),
    Case(
        'make_dual',
        lambda x, y: torch.ops.aten._make_dual(x, y, 0),
        inputs((4, 6), (4, 6)),
        F32,
        xfail(RuntimeError, 'torch.export finds no forward AD level 0'),
    ),
    Case(
        'copy_from',
        lambda x, y: torch.ops.aten._copy_from(x, y),
        inputs((4, 6), (4, 6)),
        F32,
        xfail(NotImplementedError, 'torch.export finds no CPU kernel for _copy_from'),
    ),
]


# Each over a dynamic dimension
DYNAMIC = [
    Case(
        'narrow_copy',
        lambda a: torch.ops.aten.narrow_copy(a, 1, 1, 3),
        inputs((2, 8, 5)),
        F32,
        shapes=SEQ,
    ),
    Case('split', lambda a: a.split([2, a.shape[1] - 2], 1), inputs((2, 8, 5)), F32, shapes=SEQ),
    Case('unfold', lambda a: a.unfold(1, 3, 2), inputs((2, 9, 5)), F32, shapes=SEQ),
    # A size `2 * n`, where no input has `n` alone
    Case(
        'even_size', lambda a: torch.where(a > 0, 1.0, 0.0), inputs((8,)), F32, shapes=({0: 2 * N},)
    ),
    # Half of an odd size `2 * n + 1`, with `n` solved from it
    Case('odd_half', lambda a: a[: a.shape[0] // 2], inputs((9,)), F32, shapes=({0: 2 * N + 1},)),
    # Pads over a dynamic batch size and dynamic padded dims
    *(
        Case(
            f'{mode}_pad{len(pad) // 2}d{label}',
            lambda a, mode=mode, pad=pad: F.pad(a, pad, mode=mode),
            inputs((2, 3, 8, 7)[: 2 + len(pad) // 2]),
            F32,
            shapes=(
                {0: N, **dict.fromkeys(range(2, 2 + len(pad) // 2), torch.export.Dim.DYNAMIC)},
            ),
        )
        for mode, label, pad in (
            ('replicate', '', (2, 1)),
            ('replicate', '', (3, 0, 1, 2)),
            ('reflect', '', (2, 1)),
            ('reflect', '_crop', (-2, 1, 1, -3)),
        )
    ),
    Case('roll_flat', lambda a: torch.roll(a, -4), inputs((2, 8, 5)), F32, shapes=SEQ),
]


test_shape = cases(CASES)
test_shape_unsupported = cases(UNSUPPORTED)
test_shape_dynamic = cases(DYNAMIC)
