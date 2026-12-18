"""Scans along one dim: cumulative sums, products, logsumexp, max, and min."""

import math

import numpy as np
import torch

from ...builder import (
    REDUCE_OPS,
    DynamicDim,
    constant,
    dtype_of,
    init_value,
    opmath,
    region,
    shape_of,
    shlo,
    storage_dtype,
    tensor_type,
)
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..values import iota, select
from .reduction import along


def prefix(values, inits, dim, combine):
    """Inclusive scan of `values` along `dim` by `combine(lhs..., rhs...)`: one `reduce_window`."""
    sizes = shape_of(values[0])
    n = sizes[dim]
    window = [1] * len(sizes)
    window[dim] = n
    pad = [[0, 0] for _ in sizes]
    pad[dim] = [n - 1, 0]
    op = shlo.ReduceWindowOp(
        [v.type for v in values],
        values,
        inits,
        window,
        window_strides=[1] * len(sizes),
        padding=np.asarray(pad, dtype=np.int64),
    )
    scalars = [tensor_type([], dtype_of(v)) for v in values]
    with region(op.regions[0], *scalars, *scalars) as args:
        shlo.ReturnOp(combine(*args))
    return list(op.results)


def cumulative(B, values, inits, xs, dim, combine):
    """`prefix` of `values` of shape `xs`, or `prefix_by_reduce` along a dynamic dimension."""
    if isinstance(xs[dim], DynamicDim):
        return prefix_by_reduce(B, values, inits, xs, dim, combine)
    return prefix(values, inits, dim, combine)


def prefix_by_reduce(B, values, inits, xs, dim, combine):
    """`prefix` along a dynamic dimension: one `reduce` over an [n, n] grid of row pairs."""
    # Rows `j` on a new dim after `dim`, those past row `i` replaced by the inits
    pairs = [*xs[: dim + 1], *xs[dim:]]
    keep = compare_values(iota(B, pairs, dim + 1), iota(B, pairs, dim), 'LE', I64)
    rows = [i for i in range(len(pairs)) if i != dim]
    spread = [
        select(keep, B.broadcast(v, pairs, rows), B.broadcast(init, pairs, []))
        for v, init in zip(values, inits)
    ]
    types = [tensor_type(xs, dtype_of(v)) for v in values]
    op = shlo.ReduceOp(types, spread, inits, [dim + 1])
    scalars = [tensor_type([], dtype_of(v)) for v in values]
    with region(op.regions[0], *scalars, *scalars) as args:
        shlo.ReturnOp(combine(*args))
    return list(op.results)


# Scans by target: the combining op
SCANS = {torch.ops.aten.cumsum.default: 'add', torch.ops.aten.cumprod.default: 'mul'}


@lowers(*SCANS)
def scan(B, node, x, dim, dtype=None):
    """Cumulative sums or products in the result's opmath type, rounded once."""
    sizes, out = B.out(node)
    if 0 in sizes:
        return B.const(0, out, sizes)
    acc = opmath(out)
    v, xs, dim = along(B, x, dim)
    kind = SCANS[node.target]
    (r,) = cumulative(
        B,
        [B.convert(v, acc)],
        [B.const(init_value(kind, acc), acc)],
        xs,
        dim,
        lambda a, b: [REDUCE_OPS[kind](a, b).result],
    )
    return B.reshape(B.convert(r, out), sizes)


def log_add_exp(a, b, dtype):
    """`log(exp(a) + exp(b))` of the running value `a` and the next element `b`.

    Real values follow `torch._refs.logaddexp`, and complex values follow ATen's
    `_log_add_exp_helper(b, a)`.
    """
    ka, kb, real = a, b, dtype
    if dtype.is_complex:
        ka, kb, real = shlo.RealOp(a).result, shlo.RealOp(b).result, storage_dtype(dtype).to_real()
    # On equal real parts, a complex `a` is the lower.
    ge = compare_values(ka, kb, 'GT' if dtype.is_complex else 'GE', real)
    hi, lo = shlo.SelectOp(ge, a, b).result, shlo.SelectOp(ge, b, a).result
    infinite = compare_values(shlo.AbsOp(ka).result, constant(math.inf, real), 'EQ', real)
    same_inf = shlo.AndOp(infinite, compare_values(ka, kb, 'EQ', real)).result
    r = shlo.AddOp(
        hi, shlo.Log1pOp(shlo.ExpOp(shlo.SubtractOp(lo, hi).result).result).result
    ).result
    if not dtype.is_complex:
        return shlo.SelectOp(same_inf, a, r).result
    # Equal infinite real parts: `lo` for -inf, and for +inf `log(e(lo) + e(hi))`, with
    # `e(z) = inf * (cos + i sin)(imag z)`, each part 0 where its cos or sin is 0
    zero, inf = constant(0, real), constant(math.inf, real)

    def axis(t):
        return select(compare_values(t, zero, 'EQ', real), zero, shlo.MulOp(inf, t).result)

    def e(z):
        angle = shlo.ImagOp(z).result
        return shlo.ComplexOp(
            axis(shlo.CosineOp(angle).result), axis(shlo.SineOp(angle).result)
        ).result

    exps = shlo.AddOp(e(lo), e(hi)).result
    # `log(abs) + i arg`, with `abs` infinite where either part is, as C99's `hypot`
    u, w = shlo.RealOp(exps).result, shlo.ImagOp(exps).result
    big = [compare_values(shlo.AbsOp(t).result, inf, 'EQ', real) for t in (u, w)]
    squares = shlo.AddOp(shlo.MulOp(u, u).result, shlo.MulOp(w, w).result).result
    norm = select(shlo.OrOp(*big).result, inf, shlo.SqrtOp(squares).result)
    log = shlo.ComplexOp(shlo.LogOp(norm).result, shlo.Atan2Op(w, u).result).result
    positive = compare_values(ka, zero, 'GT', real)
    r = select(same_inf, select(positive, log, lo), r)
    # A NaN in either part of either value gives NaN in both parts.
    nan = shlo.OrOp(compare_values(a, a, 'NE', dtype), compare_values(b, b, 'NE', dtype)).result
    return select(nan, constant(complex(math.nan, math.nan), dtype), r)


@lowers(torch.ops.aten.logcumsumexp.default, torch.ops.aten._logcumsumexp.default)
def logcumsumexp(B, node, x, dim):
    """Cumulative `log_add_exp` along `dim` in the result's opmath type, rounded once."""
    sizes, out = B.out(node)
    if 0 in sizes:
        return B.const(0, out, sizes)
    acc = opmath(out)
    v, xs, dim = along(B, x, dim)
    w = B.convert(v, acc)
    (r,) = cumulative(
        B, [w], [B.const(-math.inf, acc)], xs, dim, lambda a, b: [log_add_exp(a, b, acc)]
    )
    return B.reshape(B.convert(r, out), sizes)


@lowers(torch.ops.aten.cummax.default, torch.ops.aten.cummin.default)
def cumulative_extreme(B, node, x, dim):
    """Cumulative max or min along `dim` and its last index, a NaN persisting once seen."""
    sizes, dtype = B.out(node, 0)
    if 0 in sizes:
        return (B.const(0, dtype, sizes), B.const(0, I64, sizes))
    v, xs, dim = along(B, x, dim)
    kind = 'max' if node.target == torch.ops.aten.cummax.default else 'min'
    idx = iota(B, xs, dim)

    def combine(a, ia, b, ib):
        # Whether (b, ib) beats (a, ia): a NaN wins, and ties go to the later index.
        better = compare_values(b, a, 'GT' if kind == 'max' else 'LT', dtype)
        same = compare_values(a, b, 'EQ', dtype)
        if dtype.is_floating_point:
            nan_a = compare_values(a, a, 'NE', dtype)
            nan_b = compare_values(b, b, 'NE', dtype)
            number_a = compare_values(a, a, 'EQ', dtype)
            better = shlo.OrOp(better, shlo.AndOp(nan_b, number_a).result).result
            same = shlo.OrOp(same, shlo.AndOp(nan_a, nan_b).result).result
        later = compare_values(ib, ia, 'GT', I64)
        pick = shlo.OrOp(better, shlo.AndOp(same, later).result).result
        return [shlo.SelectOp(pick, b, a).result, shlo.SelectOp(pick, ib, ia).result]

    inits = [B.const(init_value(kind, dtype), dtype), B.const(-1, I64)]
    r, i = cumulative(B, [v, idx], inits, xs, dim, combine)
    return (B.reshape(r, sizes), B.reshape(i, sizes))
