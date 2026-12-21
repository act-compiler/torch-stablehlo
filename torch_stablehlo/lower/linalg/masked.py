"""Indexing at per-matrix indices, which vary across the batch, by masks and reductions."""

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from ..values import iota, mul, select
from .matrix import cmp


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
