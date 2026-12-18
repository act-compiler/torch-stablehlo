"""Pooling: max, average, and adaptive, over windows of the trailing dims."""

import functools
import math

import numpy as np
import torch

from ...builder import (
    DynamicDim,
    dtype_of,
    init_value,
    opmath,
    region,
    shape_of,
    shlo,
    static,
    tensor_type,
)
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..values import array, iota
from .resample import pick

# An index past every input position, which loses every tie
LAST = torch.iinfo(I64).max


def reduce_window(vals, inits, sizes, kernel, stride, pad, dilation, base=None):
    """A `ReduceWindowOp` over the trailing dims of `vals`, with its region left to the caller."""
    n = len(kernel)
    ones = [1] * (len(shape_of(vals[0])) - n)
    pad = np.asarray([[0, 0]] * len(ones) + [list(p) for p in pad], dtype=np.int64)
    return shlo.ReduceWindowOp(
        [tensor_type(sizes, dtype_of(v)) for v in vals],
        vals,
        inits,
        ones + list(kernel),
        window_strides=ones + list(stride),
        base_dilations=None if base is None else ones + list(base),
        window_dilations=ones + list(dilation),
        padding=pad,
    )


def window(B, v, sizes, kernel, stride, pad, dilation, kind, base=None):
    """`v` reduced by `kind` over pooling windows, in its dtype."""
    dtype = dtype_of(v)
    init = B.const(init_value(kind, dtype), dtype)
    op = reduce_window([v], [init], sizes, kernel, stride, pad, dilation, base)
    with region(op.regions[0], *[tensor_type([], dtype)] * 2) as (a, b):
        shlo.ReturnOp([(shlo.MaxOp if kind == 'max' else shlo.AddOp)(a, b).result])
    return op.results[0]


def prod(sizes):
    """The product of `sizes`, a `DynamicDim` of its expression if any size is dynamic."""
    if static(sizes):
        return math.prod(sizes)
    return DynamicDim(math.prod(s.expr if isinstance(s, DynamicDim) else s for s in sizes))


def max_index(op, dtype, last_nan=False):
    """Fill reduction `op`'s region as `argmax` picks: NaN wins, and ties go to the lower index."""
    sv, si = tensor_type([], dtype), tensor_type([], I64)
    with region(op.regions[0], sv, si, sv, si) as (a, ia, b, ib):
        more = compare_values(a, b, 'GT', dtype)
        same = compare_values(a, b, 'EQ', dtype)
        if dtype.is_floating_point:
            nan_a = compare_values(a, a, 'NE', dtype)
            nan_b = compare_values(b, b, 'NE', dtype)
            number_b = compare_values(b, b, 'EQ', dtype)
            more = shlo.OrOp(more, shlo.AndOp(nan_a, number_b).result).result
            both = shlo.AndOp(nan_a, nan_b).result
            same = shlo.OrOp(same, both).result
        lower = compare_values(ia, ib, 'LT', I64)
        # Of two NaNs, the higher index wins if `last_nan`.
        if last_nan and dtype.is_floating_point:
            lower = shlo.XorOp(lower, both).result
        win = shlo.OrOp(more, shlo.AndOp(same, lower).result).result
        shlo.ReturnOp([shlo.SelectOp(win, a, b).result, shlo.SelectOp(win, ia, ib).result])


def spatial(node):
    """The spatial rank of pooling `node`: 3 for a 3-D op, else 2."""
    return 3 if '3d' in str(node.target) else 2


def each(a, n):
    """Pooling argument `a`, an int or a list of 1 or `n` ints, as `n` ints."""
    a = [a] if isinstance(a, int) else list(a)
    return a * n if len(a) == 1 else a


def pads(xs, sizes, kernel, stride, padding, dilation, ceil_mode):
    """(lo, hi) padding per spatial dim, with `hi` reaching the last window in ceil mode."""
    if not ceil_mode:
        return [[p, p] for p in padding]
    shape = zip(xs, sizes, kernel, stride, padding, dilation)
    # A dynamic size is padded by `s - 1` more, which `trim` cuts.
    return [
        [p, max(p, (o - 1) * s + d * (k - 1) + 1 - n - p) if static([n, o]) else p + s - 1]
        for n, o, k, s, p, d in shape
    ]


def trim(B, v, sizes):
    """`v` sliced to `sizes` along each larger or dynamic trailing dim."""
    lead = len(shape_of(v)) - len(sizes)
    for d, s in enumerate(sizes, lead):
        if shape_of(v)[d] != s:
            v = B.slice_dim(v, d, 0, s if isinstance(s, int) else B.sized(s))
    return v


def divisors(B, xs, sizes, kernel, stride, padding, ceil_mode, include_pad, override):
    """ATen's `avg_pool` divisor per output window, or `override`."""
    if override:
        return np.full([], float(override))
    if not static([*xs, *sizes]):
        # Every window is whole: no ceil-mode or padding remainder.
        if not ceil_mode and (include_pad or not any(padding)):
            return np.full([], float(math.prod(kernel)))
        return dynamic_divisors(B, xs, sizes, kernel, stride, padding, include_pad)
    # The window clipped to the padded input, and to the input unless `include_pad`
    counts = []
    for n, o, k, s, p in zip(xs, sizes, kernel, stride, padding):
        start = np.arange(o) * s - p
        end = np.minimum(start + k, n + p)
        if not include_pad:
            start, end = np.maximum(start, 0), np.minimum(end, n)
        counts.append(end - start)
    return functools.reduce(np.multiply.outer, counts).astype(np.float64)


def dynamic_divisors(B, xs, sizes, kernel, stride, padding, include_pad):
    """`divisors` over dynamic dimensions, as an i64 value."""
    count = None
    for j, (n, o, k, s, p) in enumerate(zip(xs, sizes, kernel, stride, padding)):
        n, k, s, p = (B.broadcast(B.sized(v), [o]) for v in (n, k, s, p))
        start = shlo.SubtractOp(shlo.MulOp(iota(B, [o], 0), s).result, p).result
        end = shlo.MinOp(shlo.AddOp(start, k).result, shlo.AddOp(n, p).result).result
        if not include_pad:
            start = shlo.MaxOp(start, B.const(0, I64, [o])).result
            end = shlo.MinOp(end, n).result
        c = shlo.SubtractOp(end, start).result
        # The outer product of each dim's lengths
        if count is not None:
            grid = sizes[: j + 1]
            c = shlo.MulOp(
                B.broadcast(count, grid, list(range(j))), B.broadcast(c, grid, [j])
            ).result
        count = c
    return count


def divide(B, v, div, sizes, dtype):
    """`v` divided over its trailing dims by `div`: an i64 value, a splat, or a constant table."""
    if not isinstance(div, np.ndarray):
        return shlo.DivOp(v, B.broadcast(B.convert(div, dtype), sizes)).result
    if np.all(div == div.flat[0]):
        return shlo.DivOp(v, B.const(float(div.flat[0]), dtype, sizes)).result
    return shlo.DivOp(v, B.broadcast(array(div, dtype), sizes)).result


def geometry(n, kernel, stride, padding, dilation=1):
    """Pooling arguments as `n` ints each, the stride defaulting to the kernel."""
    kernel = each(kernel, n)
    return kernel, each(stride, n) if stride else kernel, each(padding, n), each(dilation, n)


@lowers(
    torch.ops.aten.max_pool2d_with_indices.default, torch.ops.aten.max_pool3d_with_indices.default
)
def max_pool(B, node, x, kernel, stride=(), padding=0, dilation=1, ceil_mode=False):
    """Each window's max and the flat input index of its first max, as `argmax` picks it."""
    n = spatial(node)
    kernel, stride, padding, dilation = geometry(n, kernel, stride, padding, dilation)
    xs, (sizes, dtype) = B.shape(x), B.out(node, 0)
    pad = pads(xs[-n:], sizes[-n:], kernel, stride, padding, dilation, ceil_mode)
    flat = iota(B, [prod(xs[-n:])], 0)
    flat = B.broadcast(B.reshape(flat, xs[-n:]), xs)
    inits = [B.const(init_value('max', dtype), dtype), B.const(LAST, I64)]
    op = reduce_window([B.v(x), flat], inits, sizes, kernel, stride, pad, dilation)
    max_index(op, dtype)
    return tuple(trim(B, r, sizes[-n:]) for r in op.results) if ceil_mode else tuple(op.results)


@lowers(torch.ops.aten.avg_pool2d.default, torch.ops.aten.avg_pool3d.default)
def avg_pool(
    B,
    node,
    x,
    kernel,
    stride=(),
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    """The window sum divided by ATen's divisor, in the opmath type."""
    n = spatial(node)
    kernel, stride, padding, ones = geometry(n, kernel, stride, padding)
    xs, (sizes, dtype) = B.shape(x), B.out(node)
    acc = opmath(dtype)
    pad = pads(xs[-n:], sizes[-n:], kernel, stride, padding, ones, ceil_mode)
    div = divisors(
        B,
        xs[-n:],
        sizes[-n:],
        kernel,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )

    def body():
        s = window(B, B.v(x), sizes, kernel, stride, pad, ones, 'add')
        return divide(B, trim(B, s, sizes[-n:]) if ceil_mode else s, div, sizes, acc)

    return B.opmath([x], body)


def bins(n_in, n_out):
    """Adaptive pooling's windows: from `i * n_in // n_out` to `ceil((i + 1) * n_in / n_out)`."""
    start = np.arange(n_out) * n_in // n_out
    end = -(-(np.arange(n_out) + 1) * n_in // n_out)
    return start, end


def adaptive(B, v, out):
    """`v` gathered into adaptive windows: values, an in-window mask, and flat input indices."""
    xs = shape_of(v)
    lead = len(xs) - len(out)
    inside, flat = np.ones([], dtype=bool), np.zeros([], dtype=np.int64)
    # Values [..., o1, m1, o2, m2, ...], with `m` the longest window of each dim
    for j, (n_in, n_out) in enumerate(zip(xs[lead:], out)):
        start, end = bins(n_in, n_out)
        m = int((end - start).max())
        idx = np.minimum(np.add.outer(start, np.arange(m)), n_in - 1)
        dim, vs = lead + 2 * j, shape_of(v)
        v = B.reshape(pick(B, v, dim, idx.reshape(-1)), [*vs[:dim], n_out, m, *vs[dim + 1 :]])
        inside = np.multiply.outer(inside, np.add.outer(start, np.arange(m)) < end[:, None])
        flat = np.add.outer(flat * n_in, idx)
    return v, inside, flat


def lengths(xs, out):
    """Each adaptive window's element count, over the trailing dims."""
    return functools.reduce(np.multiply.outer, [e - s for s, e in map(bins, xs, out)])


@lowers(torch.ops.aten._adaptive_avg_pool2d.default, torch.ops.aten._adaptive_avg_pool3d.default)
def adaptive_avg_pool(B, node, x, output_size):
    """The decomposition's window mean in the opmath type, with values outside the window zeroed."""
    sizes, dtype = B.out(node)
    acc = opmath(dtype)
    n = len(output_size)

    def body():
        v, inside, _ = adaptive(B, B.v(x), sizes[-n:])
        vs = shape_of(v)
        keep = B.broadcast(array(inside, torch.bool), vs)
        v = shlo.SelectOp(keep, v, B.const(0, acc, vs)).result
        lead = len(vs) - 2 * n
        s, _ = B.reduce(v, [lead + 2 * j + 1 for j in range(n)], 'add')
        return divide(B, s, lengths(B.shape(x)[-n:], sizes[-n:]), sizes, acc)

    return B.opmath([x], body)


@lowers(torch.ops.aten.adaptive_max_pool2d.default, torch.ops.aten.adaptive_max_pool3d.default)
def adaptive_max_pool(B, node, x, output_size):
    """Each adaptive window's max and flat input index of its first max, as `argmax` picks it."""
    sizes, dtype = B.out(node, 0)
    n = len(output_size)
    # Unequal windows pick the last of several NaNs, as ATen's kernel does.
    uneven = any(i % o for i, o in zip(B.shape(x)[-n:], sizes[-n:]))
    v, inside, flat = adaptive(B, B.v(x), sizes[-n:])
    vs = shape_of(v)
    keep = B.broadcast(array(inside, torch.bool), vs)
    v = shlo.SelectOp(keep, v, B.const(init_value('max', dtype), dtype, vs)).result
    flat = B.broadcast(array(flat, I64), vs)
    flat = shlo.SelectOp(keep, flat, B.const(LAST, I64, vs)).result
    lead = len(vs) - 2 * n
    inits = [B.const(init_value('max', dtype), dtype), B.const(LAST, I64)]
    rs = [tensor_type(sizes, dtype), tensor_type(sizes, I64)]
    op = shlo.ReduceOp(rs, [v, flat], inits, [lead + 2 * j + 1 for j in range(n)])
    max_index(op, dtype, uneven)
    return tuple(op.results)
