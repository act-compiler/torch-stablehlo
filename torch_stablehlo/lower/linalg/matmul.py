"""Contraction lowerings for matrix multiplications.

`addmm` and its variants, `addr`, and `_trilinear` are lowered here too.
bf16 and f16 products accumulate in f32.
"""

import torch

from ...builder import element_type, ir, opmath, shlo, tensor_type
from ...dtypes import F32_ACCUMULATED
from .. import lowers
from ..values import mul


def dot(a, b, sizes, dtype, lhs_contract, rhs_contract, batch=()):
    """Contract `a` with `b` into `dtype`, accumulating bf16, f16, and f32 products in f32."""
    nums = shlo.DotDimensionNumbers.get(
        lhs_batching_dimensions=list(batch),
        rhs_batching_dimensions=list(batch),
        lhs_contracting_dimensions=list(lhs_contract),
        rhs_contracting_dimensions=list(rhs_contract),
    )
    e = ir.RankedTensorType(a.type).element_type
    attrs = {}
    if e in [element_type(d) for d in (*F32_ACCUMULATED, torch.float32)]:
        # Operands keep their type, and products accumulate in f32.
        attrs = {
            'precision_config': ir.ArrayAttr.get([shlo.PrecisionAttr.get('DEFAULT')] * 2),
            'algorithm': shlo.DotAlgorithm.get(e, e, element_type(torch.float32), 1, 1, 1, False),
        }
    return shlo.DotGeneralOp(tensor_type(sizes, dtype), a, b, nums, **attrs).result


# Contracting dims of lhs and rhs, then batch dims
CONTRACTIONS = {
    torch.ops.aten.mm.default: ([1], [0], []),
    torch.ops.aten.mm.dtype: ([1], [0], []),
    torch.ops.aten.bmm.default: ([2], [1], [0]),
    torch.ops.aten.bmm.dtype: ([2], [1], [0]),
    torch.ops.aten.mv.default: ([1], [0], []),
    torch.ops.aten.dot.default: ([0], [0], []),
}


@lowers(*CONTRACTIONS)
def contraction(B, node, a, b, out_dtype=None):
    sizes, dtype = B.out(node)
    return dot(B.v(a), B.v(b), sizes, dtype, *CONTRACTIONS[node.target])


def scaled(B, v, factor, sizes, dtype):
    return v if factor == 1 else shlo.MulOp(v, B.const(factor, dtype, sizes)).result


def plus_scaled(B, bias, product, beta, sizes, dtype):
    """`beta * bias + product` in `dtype`, without the bias when `beta` is 0."""
    if beta == 0:
        return product
    return shlo.AddOp(scaled(B, B.operand(bias, sizes, dtype), beta, sizes, dtype), product).result


# Contractions plus a scaled bias, with dims as in `CONTRACTIONS`
BIASED = {
    torch.ops.aten.addmm.default: CONTRACTIONS[torch.ops.aten.mm.default],
    torch.ops.aten.baddbmm.default: CONTRACTIONS[torch.ops.aten.bmm.default],
    torch.ops.aten.addmv.default: CONTRACTIONS[torch.ops.aten.mv.default],
    torch.ops.aten.addbmm.default: ([0, 2], [0, 1], []),
}


@lowers(*BIASED)
def addmm(B, node, bias, a, b, beta=1, alpha=1):
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    # Product, scaling, and bias in the opmath type, rounded once
    def body():
        product = dot(B.v(a), B.v(b), sizes, acc, *BIASED[node.target])
        return plus_scaled(B, bias, scaled(B, product, alpha, sizes, acc), beta, sizes, acc)

    return B.opmath([bias, a, b], body, exact=(a, b))


@lowers(torch.ops.aten.addr.default)
def addr(B, node, bias, u, v, beta=1, alpha=1):
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    # `beta * bias + alpha * outer(u, v)` in the opmath type, rounded once
    def body():
        outer = shlo.MulOp(B.broadcast(B.v(u), sizes, [0]), B.broadcast(B.v(v), sizes, [1])).result
        return plus_scaled(B, bias, scaled(B, outer, alpha, sizes, acc), beta, sizes, acc)

    return B.opmath([bias, u, v], body)


@lowers(torch.ops.aten._trilinear.default)
def trilinear(B, node, i1, i2, i3, expand1, expand2, expand3, sumdim, unroll_dim=1):
    """`_trilinear` in the opmath type: the unsqueezed inputs' product, summed over `sumdim`."""
    sizes = B.out(node)[0]
    full = len(B.shape(i1)) + len(expand1)
    shape = [1] * full
    views = []
    for t, expand in ((i1, expand1), (i2, expand2), (i3, expand3)):
        ts = iter(B.shape(t))
        dims = [1 if d in expand else next(ts) for d in range(full)]
        shape = list(torch.broadcast_shapes(shape, dims))
        views.append((t, dims))

    def body():
        out = None
        for t, dims in views:
            v = B.broadcast(B.reshape(B.v(t), dims), shape, list(range(full)))
            out = v if out is None else mul(out, v)
        if sumdim:
            out = B.reduce(out, sorted(sumdim), 'add')[0]
        return B.reshape(out, sizes)

    return B.opmath([i1, i2, i3], body)
