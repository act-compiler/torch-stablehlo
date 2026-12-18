"""Complex-number ops (`complex`, `polar`, conjugation, `view_as_real`, `view_as_complex`, and
`angle`) and `hypot`."""

import math

import torch

from ...builder import opmath, shlo, storage_dtype
from ...compare import compare_values
from .. import lowers
from ..values import conj


def part_dtype(node):
    """The dtype of the parts of `node`'s complex result, upcast to f32 for complex32."""
    return storage_dtype(node.meta['val'].dtype).to_real()


@lowers(torch.ops.aten.complex.default)
def complex_parts(B, node, re, im):
    sizes = B.out(node)[0]
    return shlo.ComplexOp(
        B.operand(re, sizes, part_dtype(node)), B.operand(im, sizes, part_dtype(node))
    ).result


@lowers(
    torch.ops.aten._conj.default,
    torch.ops.aten._conj_physical.default,
)
def conjugate(B, node, x):
    return conj(B.operand(x, *B.out(node)))


@lowers(torch.ops.aten.polar.default)
def polar(B, node, r, theta):
    sizes = B.out(node)[0]
    a, t = B.operand(r, sizes, part_dtype(node)), B.operand(theta, sizes, part_dtype(node))
    re = shlo.MulOp(a, shlo.CosineOp(t).result).result
    im = shlo.MulOp(a, shlo.SineOp(t).result).result
    return shlo.ComplexOp(re, im).result


@lowers(torch.ops.aten.view_as_real.default, torch.ops.aten.view_as_real_copy.default)
def view_as_real(B, node, x):
    xs = B.shape(x)
    one = [*xs, 1]
    re = B.reshape(shlo.RealOp(B.v(x)).result, one)
    im = B.reshape(shlo.ImagOp(B.v(x)).result, one)
    # Upcast parts converted back to the result dtype
    return B.convert(shlo.ConcatenateOp([re, im], len(xs)).result, B.out(node)[1])


@lowers(torch.ops.aten.view_as_complex.default)
def view_as_complex(B, node, x):
    sizes = B.out(node)[0]
    re, im = (B.reshape(B.slice_dim(B.v(x), -1, i, i + 1), sizes) for i in (0, 1))
    return shlo.ComplexOp(B.convert(re, part_dtype(node)), B.convert(im, part_dtype(node))).result


@lowers(torch.ops.aten.angle.default)
def angle(B, node, x):
    """ATen's `angle`: `atan2(im, re)` for a complex `x`, else pi where `x < 0` and 0 elsewhere."""
    sizes, dtype = B.out(node)
    v = B.v(x)
    if B.dtype(x).is_complex:
        # The angle of an upcast complex input, converted to the result dtype
        return B.convert(shlo.Atan2Op(shlo.ImagOp(v).result, shlo.RealOp(v).result).result, dtype)
    # A real input, in the float result dtype
    v = B.operand(x, sizes, dtype)
    zero = B.const(0, dtype, sizes)
    below = compare_values(v, zero, 'LT', dtype)
    r = shlo.SelectOp(below, B.const(math.pi, dtype, sizes), zero).result
    # A NaN input stays NaN.
    return shlo.SelectOp(compare_values(v, v, 'NE', dtype), v, r).result


@lowers(torch.ops.aten.hypot.default)
def hypot(B, node, a, b):
    """`hypot` in the opmath type: `m * sqrt(1 + (n / m)^2)`, where `m >= n` are the magnitudes."""
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    def body():
        x, y = (shlo.AbsOp(B.operand(t, sizes, acc)).result for t in (a, b))
        big, small = shlo.MaxOp(x, y).result, shlo.MinOp(x, y).result
        r = shlo.DivOp(small, big).result
        root = shlo.SqrtOp(shlo.AddOp(B.const(1, acc, sizes), shlo.MulOp(r, r).result).result)
        h = shlo.MulOp(big, root.result).result
        # 0 where m = 0, and inf where either operand is infinite, even if the other is NaN
        zero = B.const(0, acc, sizes)
        h = shlo.SelectOp(compare_values(big, zero, 'EQ', acc), zero, h).result
        inf = B.const(math.inf, acc, sizes)
        side = shlo.OrOp(*(compare_values(t, inf, 'EQ', acc) for t in (x, y))).result
        return shlo.SelectOp(side, inf, h).result

    return B.opmath([a, b], body)
