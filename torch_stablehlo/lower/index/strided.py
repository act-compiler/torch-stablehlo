"""Strided views of contiguous storage: `as_strided`, `diagonal`, and their scatters."""

import torch

from ...builder import shlo, static
from ...dtypes import I64
from .. import lowers
from ..values import iota
from .gather import pick
from .scatter import put
from .sizes import numel, splat


def positions(B, sizes, strides, offset):
    """i64 storage positions `offset + sum(i_d * strides[d])` over `sizes`."""
    at = splat(B, offset, sizes)
    for d, st in enumerate(strides):
        i = iota(B, sizes, d)
        at = shlo.AddOp(at, shlo.MulOp(i, splat(B, st, sizes)).result).result
    return at


def strided(B, node, x, sizes, strides, offset):
    """The view of `x`'s contiguous storage with `sizes`, `strides`, and storage offset `offset`."""
    if 0 in sizes:
        return B.const(0, B.dtype(x), sizes)
    flat = B.reshape(B.v(x), [numel(B, B.shape(x))])
    return pick(flat, positions(B, sizes, strides, offset), sizes)


def strided_put(B, x, src, sizes, strides, offset):
    """`x` with `src` written into its storage view of `sizes`, `strides`, and offset `offset`."""
    xs = B.shape(x)
    n, k = numel(B, xs), numel(B, sizes)
    if isinstance(k, int) and not k:
        return B.v(x)
    at = B.reshape(positions(B, sizes, strides, offset), [k, 1])
    upd = B.reshape(B.convert(src, B.dtype(x)), [k])
    return B.reshape(put(B.reshape(B.v(x), [n]), at, upd, [], [0], 1), xs)


@lowers(torch.ops.aten.as_strided.default, torch.ops.aten.as_strided_copy.default)
def as_strided(B, node, x, sizes, strides, offset=None):
    # A view of the contiguous input's storage, by one gather
    view = [[B.num(s) for s in v] for v in (sizes, strides)]
    return strided(B, node, x, *view, B.num(offset or 0))


@lowers(torch.ops.aten.as_strided_scatter.default)
def as_strided_scatter(B, node, x, src, sizes, strides, offset=None):
    # Following `torch._refs.as_strided_scatter`, by one scatter
    view = [[B.num(s) for s in v] for v in (sizes, strides)]
    return strided_put(B, x, B.v(src), *view, B.num(offset or 0))


def times(B, c, s):
    """Int `c` times size `s`, an int or an i64 scalar."""
    return c * s if isinstance(s, int) else shlo.MulOp(B.const(c, I64), B.sized(s)).result


def diagonal_view(B, xs, offset, dim1, dim2):
    """Strides and storage offset of a diagonal view of a contiguous tensor of shape `xs`."""
    rank = len(xs)
    dim1, dim2 = dim1 % rank, dim2 % rank
    # The contiguous strides, each an int or an i64 scalar
    st = [1]
    for s in reversed(xs[1:]):
        st.insert(0, numel(B, [st[0], s]))
    start = times(B, offset, st[dim2]) if offset >= 0 else times(B, -offset, st[dim1])
    # Following `torch._refs.diagonal`: the two dims merge into a last dim.
    a, b = st[dim1], st[dim2]
    both = a + b if static([a, b]) else shlo.AddOp(B.sized(a), B.sized(b)).result
    strides = [st[d] for d in range(rank) if d not in (dim1, dim2)] + [both]
    return strides, start


@lowers(torch.ops.aten.diagonal.default, torch.ops.aten.diagonal_copy.default)
def diagonal(B, node, x, offset=0, dim1=0, dim2=1):
    # Following `torch._refs.diagonal`, through `as_strided`
    sizes, _ = B.out(node)
    strides, start = diagonal_view(B, B.shape(x), offset, dim1, dim2)
    return strided(B, node, x, sizes, strides, start)


@lowers(torch.ops.aten.diagonal_scatter.default)
def diagonal_scatter(B, node, x, src, offset=0, dim1=0, dim2=1):
    # Following `torch._refs.diagonal_scatter`: `src` copied into the diagonal view of `x`
    strides, start = diagonal_view(B, B.shape(x), offset, dim1, dim2)
    return strided_put(B, x, B.v(src), B.shape(src), strides, start)
