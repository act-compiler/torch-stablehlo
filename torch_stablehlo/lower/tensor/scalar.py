"""Scalar lowerings: tuple items, size reads, symbolic scalar arithmetic, and `item()`."""

import math
import operator

import torch

from ...sizes import scalar_dtype
from .. import lowers


@lowers(operator.getitem)
def getitem(B, node, t, i):
    return B.v(t)[i]


@lowers(torch.ops.aten.sym_size.int)
def sym_size(B, node, x, dim):
    return B.dim(B.v(x), dim)


@lowers(
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
    operator.pow,
    operator.neg,
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
    operator.and_,
    operator.or_,
    operator.lshift,
    operator.rshift,
    math.floor,
    math.ceil,
    math.trunc,
    round,
    torch.sym_float,
    torch.sym_not,
    torch.sym_ite,
    torch.sym_max,
    torch.sym_min,
    torch._sym_sqrt,
)
def sym_value(B, node, *args):
    """A SymInt, SymFloat, or SymBool, from its symbolic expression or as a constant."""
    return B.scalar(node.meta['val'])


@lowers(torch.ops.aten._local_scalar_dense.default)
def local_scalar_dense(B, node, x):
    # `x.item()`: bool stays bool, integers become i64, and floats become f64.
    return B.convert(B.reshape(B.v(x), []), scalar_dtype(node.meta['val']))
