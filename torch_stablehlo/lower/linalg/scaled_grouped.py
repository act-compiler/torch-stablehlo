"""Scaled grouped matrix multiplications: `_grouped_mm` of the operands times their row scales.

A group is a batch entry of a 3-D operand, or a span of rows or of K that `offs` delimits.
Row scales have the shapes that `_meta_grouped_mm_common` checks.
PyTorch defines no per-group layout for other scales.
"""

import math

import torch
from torch.nn.functional import ScalingType

from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..index.gather import pick
from ..values import add, iota, mul, transposed
from .matmul import grouped
from .scaled import BLOCK32, F32, ROWWISE, SWIZZLE_32_4_4, listed, operand


def factor(B, s, sizes, on_k, offs):
    """Broadcast row scales `s` to `sizes`, whose last dim is K, per K group if `on_k`."""
    if len(sizes) == 3:
        return B.broadcast(B.convert(B.v(s), F32), sizes, [0, 1])
    if not on_k:
        return B.broadcast(B.convert(B.v(s), F32), sizes, [0])
    rows, k = sizes
    # Each K index's group: the number of group ends at or before it
    ends = B.convert(B.v(offs), I64)
    groups = B.shape(offs)[0]
    hit = compare_values(B.broadcast(ends, [k, groups], [1]), iota(B, [k, groups], 0), 'LE', I64)
    g = B.reduce(B.convert(hit, I64), [1], 'add')[0]
    # Each scale is at `group * rows + row`, which `stablehlo.gather` clamps.
    g = B.broadcast(g, sizes, [1])
    place = add(mul(g, B.const(rows, I64, sizes)), iota(B, sizes, 0))
    flat = B.convert(B.reshape(B.v(s), [math.prod(B.shape(s))]), F32)
    return pick(flat, B.reshape(place, [*sizes, 1]), sizes)


def scaled_grouped(B, node, a, b, scales_a, scales_b, offs):
    """Grouped `a @ b`, each operand in f32 times its row scales, rounded once."""
    for _, recipe, _ in (*scales_a, *scales_b):
        if recipe != ROWWISE:
            raise NotImplementedError(
                f'{node.target} with {ScalingType(recipe).name} scales is not supported: '
                'PyTorch defines no per-group layout for them. Pass RowWise scales.'
            )
    da, db = len(B.shape(a)), len(B.shape(b))
    sizes, dtype = B.out(node)
    va, sa = operand(B, a, da - 1)
    vb, sb = operand(B, b, db - 2)
    for s, _, _ in scales_a:
        va = mul(va, factor(B, s, sa, da == db, offs))
    # Scale `b` with K last, then transpose it back.
    swap = [*range(db - 2), db - 1, db - 2]
    for s, _, _ in scales_b:
        u = factor(B, s, [sb[d] for d in swap], da == db, offs)
        vb = mul(vb, transposed(u, swap))
    return grouped(B, va, vb, offs, sizes, dtype)


@lowers(torch.ops.aten._scaled_grouped_mm.default)
def scaled_grouped_mm(
    B,
    node,
    a,
    b,
    scale_a,
    scale_b,
    offs=None,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    # The meta kernel rejects a bias or `scale_result`.
    # f32 scales are RowWise, and e8m0 scales are MX blocks of 32.
    recipe = ROWWISE if B.dtype(scale_a) == F32 else BLOCK32
    sides = [(scale_a, recipe, SWIZZLE_32_4_4)], [(scale_b, recipe, SWIZZLE_32_4_4)]
    return scaled_grouped(B, node, a, b, *sides, offs)


@lowers(torch.ops.aten._scaled_grouped_mm_v2.default)
def scaled_grouped_mm_v2(
    B,
    node,
    a,
    b,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    offs=None,
    bias=None,
    out_dtype=None,
    contraction_dim=(),
    use_fast_accum=False,
):
    if bias is not None:
        raise NotImplementedError(
            f'{node.target} with a bias is not supported: PyTorch defines no bias shape for a '
            'grouped matrix multiplication. Add the bias after the call.'
        )
    ranks = len(B.shape(a)), len(B.shape(b))
    if [d % r for d, r in zip(contraction_dim, ranks)] not in ([], [ranks[0] - 1, ranks[1] - 2]):
        raise NotImplementedError(
            f'{node.target} with contraction_dim {list(contraction_dim)} is not supported: its '
            'meta kernel infers the result shape only for (-1, -2). Transpose the operands to '
            'contract over those dims.'
        )
    sides = listed(scale_a, recipe_a, swizzle_a), listed(scale_b, recipe_b, swizzle_b)
    return scaled_grouped(B, node, a, b, *sides, offs)
