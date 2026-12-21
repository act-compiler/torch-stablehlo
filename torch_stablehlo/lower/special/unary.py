"""Unary special functions, in the opmath type."""

from functools import partial

import torch

from ...builder import opmath
from .. import lowers
from .airy import airy_ai_math
from .bessel import (
    i0_math,
    i0e_math,
    i1_math,
    j0_math,
    j1_math,
    k_math,
    spherical_j0_math,
    y0_math,
    y1_math,
)
from .erf import erfcx_math, ndtri_math
from .ops import Ops

UNARY = {
    torch.ops.aten.i0.default: i0_math,
    torch.ops.aten.special_i0e.default: i0e_math,
    torch.ops.aten.special_i1.default: i1_math,
    torch.ops.aten.special_erfcx.default: erfcx_math,
    torch.ops.aten.special_ndtri.default: ndtri_math,
    torch.ops.aten.special_bessel_j0.default: j0_math,
    torch.ops.aten.special_bessel_j1.default: j1_math,
    torch.ops.aten.special_bessel_y0.default: y0_math,
    torch.ops.aten.special_bessel_y1.default: y1_math,
    torch.ops.aten.special_modified_bessel_i0.default: i0_math,
    torch.ops.aten.special_modified_bessel_i1.default: partial(i1_math, modified=True),
    torch.ops.aten.special_modified_bessel_k0.default: partial(k_math, order=0, scaled=False),
    torch.ops.aten.special_modified_bessel_k1.default: partial(k_math, order=1, scaled=False),
    torch.ops.aten.special_scaled_modified_bessel_k0.default: partial(k_math, order=0, scaled=True),
    torch.ops.aten.special_scaled_modified_bessel_k1.default: partial(k_math, order=1, scaled=True),
    torch.ops.aten.special_spherical_bessel_j0.default: spherical_j0_math,
    torch.ops.aten.special_airy_ai.default: airy_ai_math,
}


@lowers(*UNARY)
def special_unary(B, node, x):
    # In the opmath type, rounded once
    sizes, dtype = B.out(node)
    m = Ops(B, sizes, opmath(dtype))
    return B.opmath([x], lambda: UNARY[node.target](m, B.operand(x, sizes, m.dtype)))
