"""Masked softmax backward, computed in the opmath type."""

import torch

from ...builder import dtype_of
from .. import lowers
from ..values import mul, select, sub


@lowers(torch.ops.aten._masked_softmax_backward.default)
def masked_softmax_backward(B, node, gy, y, mask, dim=None):
    """`y * (gy - sum(gy * y))` over kept entries, else 0.

    `gy * y` is rounded to the result dtype before the sum.
    """
    sizes, dtype = B.out(node)
    # A 0-dim input is treated as one element.
    shape = sizes or [1]
    dim = (len(shape) - 1 if dim is None else dim) % len(shape)

    def body():
        g, v, dropped = (B.reshape(B.v(a), shape) for a in (gy, y, mask))
        zero = B.const(0, dtype_of(g), shape)
        gv = B.convert(B.convert(mul(g, v), dtype), dtype_of(g))
        total, _ = B.reduce(select(dropped, zero, gv), [dim], 'add')
        r = mul(v, sub(g, B.back(total, shape, [dim])))
        return B.reshape(select(dropped, zero, r), sizes)

    return B.opmath([gy, y], body)
