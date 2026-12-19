"""Unary special functions, in the opmath type."""

import torch

from ...builder import opmath
from .. import lowers
from .erf import erfcx_math, ndtri_math
from .ops import Ops

UNARY = {
    torch.ops.aten.special_erfcx.default: erfcx_math,
    torch.ops.aten.special_ndtri.default: ndtri_math,
}


@lowers(*UNARY)
def special_unary(B, node, x):
    # In the opmath type, rounded once
    sizes, dtype = B.out(node)
    m = Ops(B, sizes, opmath(dtype))
    return B.opmath([x], lambda: UNARY[node.target](m, B.operand(x, sizes, m.dtype)))
