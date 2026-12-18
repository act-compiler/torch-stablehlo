"""Scaled matrix multiplications: fp8 and fp4 operands times their scales, contracted in f32.

K is the contracted dim: `a` is `[M, K]` and `b` is `[K, N]`.
Tensorwise and rowwise scales follow ATen's `_scaled_mm_out_cpu_emulated`.
A block scale multiplies its block as the OCP Microscaling Formats (MX) Specification defines.
Scale layouts follow PyTorch's meta kernels and its `to_blocked` test helper.
"""

import math

import torch

from ...builder import shlo, unpack_fp4
from ...dtypes import FP4
from .. import lowers
from ..values import add, mul, transposed
from .matmul import dot

F32 = torch.float32
# `ScalingType` values: one scale, one per row or column, or one per block
TENSORWISE, ROWWISE, BLOCK16, BLOCK32, BLOCK128, SQUARE128 = 0, 1, 2, 3, 4, 5
# Each block recipe's shape: rows of `a` or columns of `b`, by values of K
BLOCKS = {BLOCK16: (1, 16), BLOCK32: (1, 32), BLOCK128: (1, 128), SQUARE128: (128, 128)}
# `SwizzleType`s: plain `[rows, K blocks]` block scales, or the layout that CUDA kernels require
NO_SWIZZLE, SWIZZLE_32_4_4 = 0, 1
# No `SwizzleType`: `_scaled_mm`'s 1x128 and 128x128 scales, laid out like their operand
AS_OPERAND = -1
# Result dtypes that `scale_result` applies to
FP8_OUT = (torch.float8_e4m3fn, torch.float8_e5m2)


def operand(B, x, dim):
    """`x` in f32, and its sizes. An fp4 `x` is unpacked along its contracting dim `dim`."""
    sizes = B.shape(x)
    if B.dtype(x) != FP4:
        return B.convert(B.v(x), F32), sizes
    pairs = B.convert(unpack_fp4(B.v(x)), F32)
    # Unpack each byte's pair along `dim`, low nibble first.
    perm = [*range(dim + 1), len(sizes), *range(dim + 1, len(sizes))]
    sizes[dim] *= 2
    return B.reshape(transposed(pairs, perm), sizes), sizes


def grid(B, s, recipe, swizzle, rows, blocks, outer):
    """Block scales `s` as a `[row blocks, K blocks]` grid, from their stored layout."""
    if swizzle == AS_OPERAND:
        # `b`'s scales are laid out like `b`: `[K blocks, column blocks]`.
        return transposed(B.v(s), [1, 0]) if outer else B.v(s)
    if recipe == SQUARE128:
        # `_scaled_mm_v2`'s 128x128 scales are `[K blocks, row blocks]`, padded along K.
        return shlo.SliceOp(transposed(B.v(s), [1, 0]), [0, 0], [rows, blocks], [1, 1]).result
    if recipe == BLOCK128:
        # `_scaled_mm_v2`'s 1x128 scales are already the grid.
        return B.v(s)
    if swizzle != SWIZZLE_32_4_4:
        raise NotImplementedError(
            f'{B.node.target} with unswizzled block scales is not supported: only the XPU and '
            'ROCm kernels read them'
        )
    # `to_blocked`'s layout: 128 x 4 tiles, each stored as 32 rows of 4 x 4 values
    tiles = [math.ceil(rows / 128), math.ceil(blocks / 4)]
    v = B.reshape(B.v(s), [*tiles, 32, 4, 4])
    v = B.reshape(transposed(v, [0, 3, 2, 1, 4]), [tiles[0] * 128, tiles[1] * 4])
    return shlo.SliceOp(v, [0, 0], [rows, blocks], [1, 1]).result


def decoded(B, v, sizes, s, recipe, swizzle, outer):
    """Multiply operand `v`, `[M, K]` if `outer` is 0 or `[K, N]` if 1, by its scales `s`."""
    if recipe in (TENSORWISE, ROWWISE):
        # ATen's `mat.to(kFloat) * scale`, broadcast
        return mul(v, B.broadcast(B.convert(B.v(s), F32), sizes))
    rows, k = sizes[outer], sizes[1 - outer]
    height, width = BLOCKS[recipe]
    counts = [math.ceil(rows / height), math.ceil(k / width)]
    # Expand each block's scale over its `height` rows and `width` values of K.
    u = B.convert(grid(B, s, recipe, swizzle, *counts, outer), F32)
    u = B.broadcast(u, [counts[0], height, counts[1], width], [0, 2])
    u = B.reshape(u, [counts[0] * height, counts[1] * width])
    if counts[0] * height != rows or counts[1] * width != k:
        u = shlo.SliceOp(u, [0, 0], [rows, k], [1, 1]).result
    return mul(v, transposed(u, [1, 0]) if outer else u)


def product(B, a, b, scales_a, scales_b, bias, contract=(1, 0)):
    """`a @ b` in f32 over `contract`, each operand times its scales, plus `bias`."""
    va, sa = operand(B, a, contract[0])
    vb, sb = operand(B, b, contract[1])
    if contract[0] == 0:
        va, sa = transposed(va, [1, 0]), sa[::-1]
    if contract[1] == 1:
        vb, sb = transposed(vb, [1, 0]), sb[::-1]
    for s, recipe, swizzle in scales_a:
        va = decoded(B, va, sa, s, recipe, swizzle, 0)
    for s, recipe, swizzle in scales_b:
        vb = decoded(B, vb, sb, s, recipe, swizzle, 1)
    sizes = [sa[0], sb[1]]
    out = dot(va, vb, sizes, F32, [1], [0])
    if bias is None:
        return out
    return add(out, B.broadcast(B.convert(B.v(bias), F32), sizes))


def recipes(B, a, b, scale_a, scale_b):
    """Recipes of `_scaled_mm`'s two scales and their swizzle, as its meta kernel infers them."""
    xa, xb = B.shape(scale_a), B.shape(scale_b)
    if math.prod(xa) == 1 and math.prod(xb) == 1:
        return TENSORWISE, TENSORWISE, SWIZZLE_32_4_4
    if B.dtype(scale_a) == torch.float8_e8m0fnu:
        return BLOCK32, BLOCK32, SWIZZLE_32_4_4
    if B.dtype(scale_a) == torch.float8_e4m3fn:
        return BLOCK16, BLOCK16, SWIZZLE_32_4_4
    m, n = B.shape(a)[0], B.shape(b)[1]
    if xa == [m, 1] and xb == [1, n]:
        return ROWWISE, ROWWISE, SWIZZLE_32_4_4
    # DeepSeek's recipes: 1x128 blocks along K, or 128x128 blocks
    return BLOCK128 if xa[0] == m else SQUARE128, BLOCK128 if xb[1] == n else SQUARE128, AS_OPERAND


def listed(scales, recipes, swizzles):
    """Zip scales, recipes, and swizzles, with a missing swizzle taken as `NO_SWIZZLE`."""
    return list(zip(scales, recipes, [*swizzles, *[NO_SWIZZLE] * len(recipes)]))


@lowers(torch.ops.aten._scaled_mm.default)
def scaled_mm(
    B,
    node,
    a,
    b,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    sizes, dtype = B.out(node)
    ra, rb, swizzle = recipes(B, a, b, scale_a, scale_b)
    out = product(B, a, b, [(scale_a, ra, swizzle)], [(scale_b, rb, swizzle)], bias)
    if scale_result is not None and dtype in FP8_OUT:
        # `_scaled_mm_out_cpu_emulated`'s `out * (1 / scale_result)`
        s = B.reshape(B.convert(B.v(scale_result), F32), [])
        out = mul(out, B.broadcast(shlo.DivOp(B.const(1, F32), s).result, sizes))
    return B.convert(out, dtype)


@lowers(torch.ops.aten._scaled_mm_v2.default)
def scaled_mm_v2(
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
    bias,
    out_dtype,
    contraction_dim=(),
    use_fast_accum=False,
):
    sizes, dtype = B.out(node)
    contract = [d % 2 for d in contraction_dim] or [1, 0]
    # Each operand's free dim: the dim that `contraction_dim` does not name
    free = [B.shape(a)[1 - contract[0]], B.shape(b)[1 - contract[1]]]
    if free != sizes:
        raise NotImplementedError(
            f'{node.target} with contraction_dim {list(contraction_dim)} is not supported: its '
            f'meta kernel gives the result shape {sizes}, but the contraction gives {free}. '
            'Transpose the operands to contract over dims (1, 0).'
        )
    sides = listed(scale_a, recipe_a, swizzle_a), listed(scale_b, recipe_b, swizzle_b)
    return B.convert(product(B, a, b, *sides, bias, contract), dtype)
