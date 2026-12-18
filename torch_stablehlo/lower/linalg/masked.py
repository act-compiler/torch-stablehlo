"""Batched outer products."""

from ...builder import shape_of
from ..values import mul


def outer(B, u, v):
    """Batched outer product `u[..., i] * v[..., j]`."""
    us = shape_of(u)
    sizes = [*us, shape_of(v)[-1]]
    lead = list(range(len(us) - 1))
    return mul(B.broadcast(u, sizes, [*lead, len(us) - 1]), B.broadcast(v, sizes, [*lead, len(us)]))
