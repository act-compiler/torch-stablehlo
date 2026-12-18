"""`tril_indices` and `triu_indices`, as `torch._refs` computes them."""

import torch
from torch._refs import _get_tril_sizes, _get_triu_sizes

from ...builder import shlo, tensor_type
from .. import lowers


def trapezoid(B, count, first, b, sign):
    """f64 row and column of each of `count` elements of a trapezoid with a first row of `first`."""
    f64 = torch.float64

    def c(v):
        return B.const(v, f64, [count])

    x = shlo.IotaOp(tensor_type([count], f64), 0).result
    # Row `floor(-b + sign * sqrt(b * b + sign * 2 * x))`
    root = shlo.SqrtOp(shlo.AddOp(c(b * b), shlo.MulOp(c(2 * sign), x).result).result).result
    rows = shlo.FloorOp(shlo.AddOp(c(-b), shlo.MulOp(c(sign), root).result).result).result
    # Column `floor(x - (2 * first - 1 + sign * row) * row * 0.5)`
    span = shlo.AddOp(c(2 * first - 1), shlo.MulOp(c(sign), rows).result).result
    span = shlo.MulOp(shlo.MulOp(span, rows).result, c(0.5)).result
    return rows, shlo.FloorOp(shlo.SubtractOp(x, span).result).result


def rectangle(B, count, col, dtype):
    """Row and column of each of `count` elements of a rectangle `col` wide."""
    x = shlo.IotaOp(tensor_type([count], dtype), 0).result
    width = B.const(col, dtype, [count])
    return shlo.DivOp(x, width).result, shlo.RemOp(x, width).result


def stacked(B, rows, cols, m):
    """The row parts and the column parts, each concatenated, stacked as [2, m]."""
    pair = [B.reshape(shlo.ConcatenateOp(p, 0).result, [1, m]) for p in (rows, cols)]
    return shlo.ConcatenateOp(pair, 0).result


@lowers(torch.ops.aten.tril_indices.default)
def tril_indices(B, node, row, col, offset=0, **kwargs):
    """Following `torch._refs.tril_indices`: a top trapezoid, then a bottom rectangle."""
    (_, m), dtype = B.out(node)
    if not m:
        return B.const(0, dtype, [2, 0])
    trap, rect, first = _get_tril_sizes(row, col, offset)
    below = max(0, -offset)
    r1, c1 = trapezoid(B, trap, first, first - 0.5, 1)
    r1 = B.convert(shlo.AddOp(r1, B.const(below, torch.float64, [trap])).result, dtype)
    r2, c2 = rectangle(B, rect, col, dtype)
    r2 = shlo.AddOp(r2, B.const(col - first + 1 + below, dtype, [rect])).result
    return stacked(B, [r1, r2], [B.convert(c1, dtype), c2], m)


@lowers(torch.ops.aten.triu_indices.default)
def triu_indices(B, node, row, col, offset=0, **kwargs):
    """Following `torch._refs.triu_indices`: a top rectangle, then a bottom trapezoid."""
    (_, m), dtype = B.out(node)
    if not m:
        return B.const(0, dtype, [2, 0])
    trap, rect, first = _get_triu_sizes(row, col, offset)
    r2, c2 = rectangle(B, rect, col, dtype)
    r1, c1 = trapezoid(B, trap, first, -0.5 - first, -1)
    r1 = shlo.AddOp(B.convert(r1, dtype), B.const(rect // col, dtype, [trap])).result
    c1 = shlo.AddOp(B.convert(c1, dtype), B.const(max(0, offset), dtype, [trap])).result
    return stacked(B, [r2, r1], [c2, c1], m)
