"""Inductor's fused multiply-add prim, which Dynamo emits for `addcmul_` and `addcdiv_` with a
`value`, and for `add_` with a tensor `alpha`."""

from ...assume import assume
from ...builder import opmath
from .. import lowers
from ..values import add, mul


@lowers('prims::fma')
def fma(B, node, a, b, c):
    """The prim's Python body, unfused: `(a * b) + c` in the opmath type."""
    sizes, dtype = B.out(node)
    acc = opmath(dtype)
    assume(
        node.target, f'(a * b) + c in {acc}, with the product rounded to {acc} before the addition'
    )
    product = mul(B.operand(a, sizes, acc), B.operand(b, sizes, acc))
    return B.convert(add(product, B.operand(c, sizes, acc)), dtype)
