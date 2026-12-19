"""Layer, group, batch, and RMS normalization, computed in the opmath type."""

import torch
from torch.utils._sympy.functions import FloorDiv

from ...builder import DynamicDim, dtype_of, opmath, shape_of, shlo
from .. import lowers
from ..reduce.reduction import count, filled
from ..reduce.statistics import moments


def affine(B, y, sizes, weight, bias, dims=None):
    """`y * weight + bias`, with the parameters broadcast along `dims` or the trailing dims."""
    if weight is not None:
        y = shlo.MulOp(y, B.broadcast(B.v(weight), sizes, dims)).result
    if bias is not None:
        y = shlo.AddOp(y, B.broadcast(B.v(bias), sizes, dims)).result
    return y


def standardized(B, v, xs, dims, eps):
    """`(v - mean) * rsqrt(var + eps)` over `dims`, with the mean, biased variance, and rstd."""
    dtype = dtype_of(v)
    mean, m2, rs = moments(B, v, dims, xs)
    var = shlo.DivOp(m2, filled(B, count(B, xs, dims), dtype, rs)).result
    rstd = shlo.RsqrtOp(shlo.AddOp(var, B.const(eps, dtype, rs)).result).result
    c = shlo.SubtractOp(v, B.back(mean, xs, dims)).result
    return shlo.MulOp(c, B.back(rstd, xs, dims)).result, mean, var, rstd


def outs(B, node, n):
    return [B.out(node, i) for i in range(n)]


@lowers(torch.ops.aten.native_layer_norm.default)
def layer_norm(B, node, x, shape, weight, bias, eps):
    """`(x - mean) * rsqrt(var + eps) * weight + bias` and the mean and rstd, in the opmath type."""
    xs = B.shape(x)
    dims = list(range(len(xs) - len(shape), len(xs)))
    results = outs(B, node, 3)

    def body():
        y, mean, _, rstd = standardized(B, B.v(x), xs, dims, eps)
        kept = [B.reshape(t, results[1][0]) for t in (mean, rstd)]
        return affine(B, y, xs, weight, bias), *kept

    return B.opmath([x, weight, bias], body, results)


@lowers(torch.ops.aten.native_group_norm.default)
def group_norm(B, node, x, weight, bias, n, c, hw, groups, eps):
    """`layer_norm` over each group of channels, with a per-channel weight and bias."""
    xs = B.shape(x)
    c, hw = (s.expr if isinstance(s, DynamicDim) else s for s in (B.num(c), B.num(hw)))
    inner = (c // groups if isinstance(c, int) else FloorDiv(c, groups)) * hw
    g = [B.num(n), groups, inner if isinstance(inner, int) else DynamicDim(inner)]
    results = outs(B, node, 3)

    def body():
        y, mean, _, rstd = standardized(B, B.reshape(B.v(x), g), g, [2], eps)
        y = affine(B, B.reshape(y, xs), xs, weight, bias, [1])
        return y, B.reshape(mean, results[1][0]), B.reshape(rstd, results[2][0])

    return B.opmath([x, weight, bias], body, results)


def momentum_update(B, stat, batch, momentum):
    """`momentum * batch + (1 - momentum) * stat`, with the `stat` product rounded to its dtype."""
    cs, acc = shape_of(batch), dtype_of(batch)
    old = shlo.MulOp(B.const(1 - momentum, acc, cs), B.convert(B.v(stat), acc)).result
    old = B.convert(B.convert(old, B.dtype(stat)), acc)
    return shlo.AddOp(shlo.MulOp(B.const(momentum, acc, cs), batch).result, old).result


# Each batch norm op's result count
BATCH_NORMS = {
    torch.ops.aten._native_batch_norm_legit.no_stats: 3,
    torch.ops.aten._native_batch_norm_legit_no_training.default: 3,
    torch.ops.aten._native_batch_norm_legit_functional.default: 5,
    torch.ops.aten._batch_norm_with_update_functional.default: 6,
}


@lowers(*BATCH_NORMS)
def batch_norm(B, node, x, weight, bias, *args):
    """The decomposition's batch norm in the opmath type.

    It also returns the saved statistics and the updated running statistics.
    """
    if node.target == torch.ops.aten._native_batch_norm_legit.no_stats:
        mean = var = None
        training, momentum, eps = args
    elif node.target == torch.ops.aten._native_batch_norm_legit_no_training.default:
        (mean, var, momentum, eps), training = args, False
    elif node.target == torch.ops.aten._batch_norm_with_update_functional.default:
        (mean, var, momentum, eps), training = args, True
    else:
        mean, var, training, momentum, eps = args
    xs = B.shape(x)
    cs = [xs[1]]
    dims = [0, *range(2, len(xs))]
    n = BATCH_NORMS[node.target]
    results = outs(B, node, n)
    # The `reserve` result and any empty result are zeros, computed outside the opmath type.
    zeros = {i for i, (s, _) in enumerate(results) if 0 in s} | ({3} if n == 6 else set())

    def body():
        # Training normalizes by the batch's biased moments.
        if training:
            y, m, biased, rstd = standardized(B, B.v(x), xs, dims, eps)
        else:
            acc = opmath(B.dtype(x))
            m = B.convert(B.v(mean), acc)
            v = shlo.AddOp(B.convert(B.v(var), acc), B.const(eps, acc, cs)).result
            rstd = shlo.RsqrtOp(v).result
            y = shlo.SubtractOp(B.v(x), B.broadcast(m, xs, [1])).result
            y = shlo.MulOp(y, B.broadcast(rstd, xs, [1])).result
        y = affine(B, y, xs, weight, bias, [1])
        if n == 3:
            ys = [y, m, rstd]
        elif not training:
            ys = [y, m, rstd, m, B.convert(B.v(var), dtype_of(m))]
        else:
            # The running variance is updated with the unbiased variance.
            acc = dtype_of(m)
            unbiased = shlo.MulOp(biased, bessel(B, count(B, xs, dims), acc, cs)).result
            ys = [
                y,
                m,
                rstd,
                momentum_update(B, mean, m, momentum),
                momentum_update(B, var, unbiased, momentum),
            ]
        if n == 6:
            ys.insert(3, None)
        return [t for i, t in enumerate(ys) if i not in zeros]

    wide = [r for i, r in enumerate(results) if i not in zeros]
    y = B.opmath([x, weight, bias], body, wide)
    y = iter(y if len(wide) > 1 else [y])
    return tuple(B.const(0, d, s) if i in zeros else next(y) for i, (s, d) in enumerate(results))


@lowers(torch.ops.aten.batch_norm_update_stats.default)
def update_stats(B, node, x, running_mean, running_var, momentum):
    """ATen's kernel: the batch mean and biased variance per channel, in the opmath type."""
    # The kernel's in-place update of the running statistics is dropped.
    xs = B.shape(x)
    dims = [0, *range(2, len(xs))]

    def body():
        mean, m2, rs = moments(B, B.v(x), dims, xs)
        return mean, shlo.DivOp(m2, filled(B, count(B, xs, dims), dtype_of(m2), rs)).result

    return B.opmath([x], body, outs(B, node, 2))


def bessel(B, n, dtype, sizes):
    """Bessel's correction `n / (n - 1)` for count `n`, computed in f64, as `dtype` over `sizes`."""
    if isinstance(n, int):
        return B.const(n / (n - 1), dtype, sizes)
    n = B.convert(n, torch.float64)
    r = shlo.DivOp(n, shlo.SubtractOp(n, B.const(1, torch.float64)).result).result
    return filled(B, r, dtype, sizes)


@lowers(torch.ops.aten.rms_norm.default, torch.ops.aten._fused_rms_norm.default)
def rms_norm(B, node, x, shape, weight=None, eps=None):
    """The decomposition's `x * rsqrt(mean(x * x) + eps) * weight` in the opmath type.

    `_fused_rms_norm` also returns the rstd.
    """
    xs = B.shape(x)
    fused = node.target == torch.ops.aten._fused_rms_norm.default
    results = [B.out(node, i) for i in range(2)] if fused else [B.out(node)]
    acc = opmath(results[0][1])
    dims = list(range(len(xs) - len(shape), len(xs)))
    eps = torch.finfo(opmath(B.dtype(x))).eps if eps is None else eps

    def body():
        v = B.v(x)
        s, _ = B.reduce(shlo.MulOp(v, v).result, dims, 'add')
        rs = [n for i, n in enumerate(xs) if i not in dims]
        ms = shlo.DivOp(s, filled(B, count(B, xs, dims), acc, rs)).result
        rstd = shlo.RsqrtOp(shlo.AddOp(ms, B.const(eps, acc, rs)).result).result
        y = shlo.MulOp(v, B.back(rstd, xs, dims)).result
        if weight is not None:
            y = shlo.MulOp(y, B.broadcast(B.v(weight), xs)).result
        return (y, B.reshape(rstd, results[1][0])) if fused else y

    return B.opmath([x, weight], body, results)
