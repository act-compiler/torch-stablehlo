"""Indexing at per-matrix indices, which vary across the batch, by masks and reductions."""

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from ..special.ops import both
from ..values import iota, mul, select
from .matrix import cmp, total


def at(B, sizes, dim, idx):
    """Mask of shape `sizes` that is true where the index along `dim` equals `idx`."""
    return cmp(iota(B, sizes, dim), B.broadcast(idx, sizes, list(range(len(shape_of(idx))))), 'EQ')


def pick(B, v, idx):
    """Element `v[..., idx]` of each vector, at per-matrix index `idx`."""
    return line(B, v, idx, len(shape_of(v)) - 1)


def line(B, x, idx, dim):
    """Select per-matrix index `idx` of `x` along `dim`, dropping that dim."""
    xs = shape_of(x)
    return total(B, select(at(B, xs, dim, idx), x, B.const(0, dtype_of(x), xs)), [dim])


def outer(B, u, v):
    """Batched outer product `u[..., i] * v[..., j]`."""
    us = shape_of(u)
    sizes = [*us, shape_of(v)[-1]]
    lead = list(range(len(us) - 1))
    return mul(B.broadcast(u, sizes, [*lead, len(us) - 1]), B.broadcast(v, sizes, [*lead, len(us)]))


def first_max(B, v, keep):
    """Max of nonnegative `v` where `keep`, and its first index, or -1 and the length if none."""
    vs = shape_of(v)
    d = len(vs) - 1
    top = B.reduce(select(keep, v, B.const(-1, dtype_of(v), vs)), [d], 'max')[0]
    hit = shlo.AndOp(keep, cmp(v, B.broadcast(top, vs, list(range(d))), 'EQ')).result
    idx = B.reduce(select(hit, iota(B, vs, d), B.const(vs[-1], I64, vs)), [d], 'min')[0]
    return top, idx


def swap_lines(B, x, p, q, dim, keep):
    """Swap per-matrix indices `p` and `q` of `x` along `dim` where `keep`."""
    xs = shape_of(x)
    others = [d for d in range(len(xs)) if d != dim]
    lp = B.broadcast(line(B, x, p, dim), xs, others)
    lq = B.broadcast(line(B, x, q, dim), xs, others)
    x = select(both(keep, at(B, xs, dim, p)), lq, x)
    return select(both(keep, at(B, xs, dim, q)), lp, x)
