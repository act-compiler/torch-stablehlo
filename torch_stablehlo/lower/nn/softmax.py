"""Softmax, log-softmax, masked softmax, and logsumexp, computed in the opmath type."""

import math

import torch

from ...builder import dtype_of, opmath, shlo
from ...compare import compare_values
from .. import lowers
from ..reduce.reduction import wrap_dims


def softmax_math(B, v, sizes, dim, log=False):
    """`exp(v - max) / sum` over `dim`, or `(v - max) - log(sum)` if `log`, in `v`'s dtype."""
    m, _ = B.reduce(v, [dim], 'max')
    shifted = shlo.SubtractOp(v, B.back(m, sizes, [dim])).result
    e = shlo.ExpOp(shifted).result
    s, _ = B.reduce(e, [dim], 'add')
    if log:
        return shlo.SubtractOp(shifted, B.back(shlo.LogOp(s).result, sizes, [dim])).result
    return shlo.DivOp(e, B.back(s, sizes, [dim])).result


@lowers(torch.ops.aten._softmax.default, torch.ops.aten._log_softmax.default)
def softmax(B, node, x, dim, half_to_float):
    sizes, out = B.out(node)
    # A 0-dim input is treated as one element.
    shape = sizes or [1]
    dim %= len(shape)
    acc = opmath(out)
    log = node.target == torch.ops.aten._log_softmax.default

    def body():
        v = B.reshape(B.operand(x, sizes, acc), shape)
        return B.reshape(softmax_math(B, v, shape, dim, log), sizes)

    return B.opmath([x], body)


# `_masked_softmax` 2-D mask types: the 4-D input dims they span
MASK_DIMS = {0: [2, 3], 1: [0, 3]}


def masked_math(B, v, masked, sizes, dim):
    """ATen's masked softmax over `dim`, where `masked` is true for dropped entries.

    A fully masked row is NaN.
    """
    dtype = dtype_of(v)
    zero, inf = B.const(0, dtype, sizes), B.const(-math.inf, dtype, sizes)
    m, _ = B.reduce(shlo.SelectOp(masked, inf, v).result, [dim], 'max')
    e = shlo.ExpOp(shlo.SubtractOp(v, B.back(m, sizes, [dim])).result).result
    e = shlo.SelectOp(masked, zero, e).result
    s, rs = B.reduce(e, [dim], 'add')
    # ATen's kernel gives NaN for a zero sum.
    empty = compare_values(s, B.const(0, dtype, rs), 'EQ', dtype)
    r = shlo.DivOp(B.const(1, dtype, rs), s).result
    r = shlo.SelectOp(empty, B.const(math.nan, dtype, rs), r).result
    return shlo.MulOp(e, B.back(r, sizes, [dim])).result


def mask_layout(B, mask, sizes, mask_type):
    """Bool `mask` broadcast to `sizes`, with a 2-D mask of a 4-D input placed by `mask_type`."""
    ms = B.shape(mask)
    dims = MASK_DIMS.get(mask_type) if len(ms) == 2 and len(sizes) == 4 else None
    return B.broadcast(B.convert(B.v(mask), torch.bool), sizes, dims)


@lowers(torch.ops.aten._masked_softmax.default)
def masked_softmax(B, node, x, mask, dim=None, mask_type=None):
    """`masked_math` in the opmath type and rounded once, following ATen's CPU kernel."""
    sizes = B.out(node)[0]
    # A 0-dim input is treated as one element.
    shape = sizes or [1]
    dim = (len(shape) - 1 if dim is None else dim) % len(shape)

    def body():
        masked = B.reshape(mask_layout(B, mask, sizes, mask_type), shape)
        v = B.reshape(B.v(x), shape)
        return B.reshape(masked_math(B, v, masked, shape, dim), sizes)

    return B.opmath([x], body)


def logsumexp_math(B, v, xs, dims):
    """`torch._refs.logsumexp` over `dims`, in `v`'s dtype.

    `exp` and `log` are computed in the opmath type.
    """
    out = dtype_of(v)
    acc = opmath(out)
    rounded = lambda op, u: B.convert(op(B.convert(u, acc)).result, out)
    rs = [s for i, s in enumerate(xs) if i not in dims]
    # The max of the real part, 0 if infinite
    real = out.to_real()
    m, _ = B.reduce(shlo.RealOp(v).result if out.is_complex else v, dims, 'max')
    inf = compare_values(shlo.AbsOp(m).result, B.const(math.inf, real, rs), 'EQ', real)
    m = B.convert(shlo.SelectOp(inf, B.const(0, real, rs), m).result, out)
    e = rounded(shlo.ExpOp, shlo.SubtractOp(v, B.back(m, xs, dims)).result)
    s, _ = B.reduce(e, dims, 'add')
    return shlo.AddOp(rounded(shlo.LogOp, s), m).result


@lowers(torch.ops.aten.logsumexp.default)
def logsumexp(B, node, x, dims, keepdim=False):
    out = B.out(node)[1]
    xs = B.shape(x)
    dims = wrap_dims(dims, len(xs))
    v = B.convert(B.v(x), out)
    return B.kept(logsumexp_math(B, v, xs, dims), dims, keepdim)
