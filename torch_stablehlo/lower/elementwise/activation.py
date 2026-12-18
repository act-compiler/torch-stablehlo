"""Activations in the opmath type, each following its reference's formula, and `glu_jvp`."""

import torch
from jax.extend.mlir.dialects import chlo

from ...builder import opmath, shlo
from ...compare import compare_values
from .. import lowers

# ATen's GELU constants `kBeta` and `kAlpha`, in f64
SQRT_2_OVER_PI = 1.4142135623730951 * 1.1283791670955126 * 0.5
SQRT_HALF = 0.7071067811865476


def gelu_math(B, x, sizes, dtype, approximate='none'):
    k = lambda c: B.const(c, dtype, sizes)
    if approximate == 'tanh':
        # 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
        cube = shlo.MulOp(shlo.MulOp(x, x).result, x).result
        inner = shlo.AddOp(x, shlo.MulOp(k(0.044715), cube).result).result
        t = shlo.TanhOp(shlo.MulOp(k(SQRT_2_OVER_PI), inner).result).result
    else:
        # x * 0.5 * (1 + erf(x * sqrt(1 / 2)))
        t = chlo.ErfOp(shlo.MulOp(x, k(SQRT_HALF)).result).result
    half = shlo.MulOp(x, k(0.5)).result
    return shlo.MulOp(half, shlo.AddOp(k(1.0), t).result).result


def hardsigmoid_math(B, x, sizes, dtype):
    # clamp(x / 6 + 0.5, 0, 1)
    k = lambda c: B.const(c, dtype, sizes)
    shifted = shlo.AddOp(shlo.DivOp(x, k(6)).result, k(0.5)).result
    return shlo.ClampOp(B.const(0, dtype), shifted, B.const(1, dtype)).result


def leaky_relu_math(B, x, sizes, dtype, negative_slope=0.01):
    pos = compare_values(x, B.const(0, dtype, sizes), 'GT', dtype)
    return shlo.SelectOp(pos, x, shlo.MulOp(x, B.const(negative_slope, dtype, sizes)).result).result


def elu_math(B, x, sizes, dtype, alpha=1, scale=1, input_scale=1):
    # x > 0 ? x * scale : (alpha * scale) * expm1(x * input_scale)
    k = lambda c: B.const(c, dtype, sizes)
    negcoef = alpha * scale
    scaled = x if input_scale == 1 else shlo.MulOp(x, k(input_scale)).result
    neg = shlo.MulOp(shlo.Expm1Op(scaled).result, k(negcoef)).result
    pos = x if scale == 1 else shlo.MulOp(x, k(scale)).result
    return shlo.SelectOp(compare_values(x, B.const(0, dtype, sizes), 'GT', dtype), pos, neg).result


# Activation formulas, each `fn(B, x, sizes, dtype, *args, **kwargs)` in the opmath type
ACTIVATIONS = {
    torch.ops.aten.gelu.default: gelu_math,
    torch.ops.aten.hardsigmoid.default: hardsigmoid_math,
    torch.ops.aten.leaky_relu.default: leaky_relu_math,
    torch.ops.aten.elu.default: elu_math,
}


@lowers(*ACTIVATIONS)
def activation(B, node, x, *args, **kwargs):
    sizes, dtype = B.out(node)
    fn = ACTIVATIONS[node.target]
    acc = opmath(dtype)
    return B.opmath([x], lambda: fn(B, B.operand(x, sizes, acc), sizes, acc, *args, **kwargs))


@lowers(torch.ops.aten.glu_jvp.default)
def glu_jvp(B, node, glu, x, dx, dim):
    """ATen's `glu_jvp_kernel` in the opmath type: `da * s + glu * (db - s * db)`."""
    sizes, dtype = B.out(node)
    dim %= len(sizes)
    acc = opmath(dtype)
    mid = sizes[dim]
    end = 2 * mid

    def body():
        k = lambda c: B.const(c, acc, sizes)
        # `b` is the second half of `x`, and `da` and `db` are the halves of `dx`.
        b = B.slice_dim(B.v(x), dim, mid, end)
        da, db = B.slice_dim(B.v(dx), dim, 0, mid), B.slice_dim(B.v(dx), dim, mid, end)
        e = shlo.ExpOp(shlo.NegOp(b).result).result
        # `s = sigmoid(b)`
        s = shlo.DivOp(k(1), shlo.AddOp(k(1), e).result).result
        rest = shlo.SubtractOp(db, shlo.MulOp(s, db).result).result
        return shlo.AddOp(shlo.MulOp(da, s).result, shlo.MulOp(B.v(glu), rest).result).result

    return B.opmath([glu, x, dx], body)
