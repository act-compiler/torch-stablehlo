"""Sizes as Python ints or i64 scalars, for indexing over dynamic dimensions."""

import math

from ...builder import shlo, static
from ...dtypes import I64


def numel(B, sizes):
    """The product of `sizes`: an int, the single dynamic size, or an i64 scalar."""
    if static(sizes):
        return math.prod(sizes)
    if len(sizes) == 1:
        return sizes[0]
    n = B.sized(sizes[0])
    for s in sizes[1:]:
        n = shlo.MulOp(n, B.sized(s)).result
    return n


def splat(B, n, sizes):
    """Size `n` broadcast to an i64 tensor of shape `sizes`."""
    if isinstance(n, int):
        return B.const(n, I64, sizes)
    return B.broadcast(B.sized(n), sizes)
