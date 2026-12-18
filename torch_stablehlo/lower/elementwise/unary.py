"""Unary ops: exact ones computed in the result dtype, and inexact ones in the opmath type."""

import math

import torch
from jax.extend.mlir.dialects import chlo

from ...builder import opmath, shlo
from ...compare import compare_values
from ...dtypes import NONNEGATIVE
from .. import lowers

UNARY = {
    torch.ops.aten.neg.default: shlo.NegOp,
    torch.ops.aten.cos.default: shlo.CosineOp,
    torch.ops.aten.sin.default: shlo.SineOp,
    torch.ops.aten.tan.default: shlo.TanOp,
    torch.ops.aten.rsqrt.default: shlo.RsqrtOp,
    torch.ops.aten.sqrt.default: shlo.SqrtOp,
    torch.ops.aten.exp.default: shlo.ExpOp,
    torch.ops.aten.expm1.default: shlo.Expm1Op,
    torch.ops.aten.log.default: shlo.LogOp,
    torch.ops.aten.log1p.default: shlo.Log1pOp,
    torch.ops.aten.tanh.default: shlo.TanhOp,
    torch.ops.aten.sigmoid.default: shlo.LogisticOp,
    torch.ops.aten.erf.default: chlo.ErfOp,
    torch.ops.aten.erfc.default: chlo.ErfcOp,
    torch.ops.aten.erfinv.default: chlo.ErfInvOp,
    torch.ops.aten.acos.default: chlo.AcosOp,
    torch.ops.aten.acosh.default: chlo.AcoshOp,
    torch.ops.aten.asin.default: chlo.AsinOp,
    torch.ops.aten.asinh.default: chlo.AsinhOp,
    torch.ops.aten.atan.default: chlo.AtanOp,
    torch.ops.aten.atanh.default: chlo.AtanhOp,
    torch.ops.aten.cosh.default: chlo.CoshOp,
    torch.ops.aten.sinh.default: chlo.SinhOp,
    torch.ops.aten.lgamma.default: chlo.LgammaOp,
    torch.ops.aten.special_i1e.default: chlo.BesselI1eOp,
    torch.ops.aten.floor.default: shlo.FloorOp,
    torch.ops.aten.ceil.default: shlo.CeilOp,
    torch.ops.aten.round.default: shlo.RoundNearestEvenOp,
    torch.ops.aten.bitwise_not.default: shlo.NotOp,
}


# Ops with a constant operand: (op, constant, index of the constant)
CONSTANT = {
    torch.ops.aten.reciprocal.default: (shlo.DivOp, 1, 0),
    torch.ops.aten.exp2.default: (shlo.PowOp, 2, 0),
    torch.ops.aten.relu.default: (shlo.MaxOp, 0, 1),
}


# Unary ops that are exact in every dtype, computed in the result dtype
EXACT = (
    torch.ops.aten.neg.default,
    torch.ops.aten.floor.default,
    torch.ops.aten.ceil.default,
    torch.ops.aten.round.default,
    torch.ops.aten.bitwise_not.default,
    torch.ops.aten.relu.default,
)


# Rounding ops, which are the identity for integer dtypes
ROUNDING = (torch.ops.aten.floor.default, torch.ops.aten.ceil.default, torch.ops.aten.round.default)


# Logarithms to a base: log(x) / log(base)
LOG_BASE = {torch.ops.aten.log2.default: 2, torch.ops.aten.log10.default: 10}


@lowers(*UNARY)
def unary(B, node, x):
    sizes, dtype = B.out(node)
    op = UNARY[node.target]
    if node.target in ROUNDING and not dtype.is_floating_point:
        return B.v(x)
    if node.target in EXACT:
        return op(B.operand(x, sizes, dtype)).result
    # In the opmath type, rounded once
    acc = opmath(dtype)
    return B.opmath([x], lambda: op(B.operand(x, sizes, acc)).result)


@lowers(torch.ops.aten.digamma.default)
def digamma(B, node, x):
    # `chlo.digamma`, with ATen's `copysign(inf, -x)` at +-0, as -1 / x
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    def body():
        v = B.operand(x, sizes, acc)
        zero = compare_values(v, B.const(0, acc, sizes), 'EQ', acc)
        edge = shlo.DivOp(B.const(-1, acc, sizes), v).result
        return shlo.SelectOp(zero, edge, chlo.DigammaOp(v).result).result

    return B.opmath([x], body)


@lowers(torch.ops.aten.polygamma.default)
def polygamma(B, node, n, x):
    # `chlo.polygamma`, and `digamma` for n = 0, as in ATen
    if n == 0:
        return digamma(B, node, x)
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    def body():
        return chlo.PolygammaOp(B.const(n, acc, sizes), B.operand(x, sizes, acc)).result

    return B.opmath([x], body)


@lowers(*CONSTANT)
def with_constant(B, node, x):
    sizes, dtype = B.out(node)
    op, value, side = CONSTANT[node.target]
    # Exact ops in the result dtype, and inexact ones in the opmath type, as in `unary`
    exact = node.target in EXACT
    acc = dtype if exact else opmath(dtype)

    def body():
        pair = [B.const(value, acc, sizes)]
        pair.insert(1 - side, B.operand(x, sizes, acc))
        return op(*pair).result

    return body() if exact else B.opmath([x], body)


@lowers(*LOG_BASE)
def log_base(B, node, x):
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    def body():
        ln = shlo.LogOp(B.operand(x, sizes, acc)).result
        return shlo.DivOp(ln, B.const(math.log(LOG_BASE[node.target]), acc, sizes)).result

    return B.opmath([x], body)


def magnitude(v, dtype):
    """`|v|`: the identity for bool and unsigned dtypes, and a real magnitude for a complex `v`."""
    return v if dtype in NONNEGATIVE else shlo.AbsOp(v).result


@lowers(torch.ops.aten.abs.default)
def absolute(B, node, x):
    # The magnitude of an upcast complex input, converted to the result dtype
    return B.convert(magnitude(B.v(x), B.dtype(x)), B.out(node)[1])


@lowers(torch.ops.aten.sign.default)
def sign(B, node, x):
    # (0 < x) - (x < 0): zero for NaN and -0
    sizes, dtype = B.out(node)
    v = B.operand(x, sizes, dtype)
    if dtype == torch.bool:
        return v
    zero = B.const(0, dtype, sizes)
    pos, neg = (compare_values(u, w, 'LT', dtype) for u, w in ((zero, v), (v, zero)))
    pos, neg = (B.convert(c, dtype) for c in (pos, neg))
    return shlo.SubtractOp(pos, neg).result
