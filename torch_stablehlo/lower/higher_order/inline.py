"""Higher-order ops that wrap one subgraph, inlined as each op's dense implementation calls it."""

import torch

from ...graph import call
from .. import lowers
from .operands import operands, state


def inlined(B, node, fn, args):
    """Subgraph `fn` on `args`, lowered inline, with its results in `node`'s structure."""
    rng = state(B, node)
    out = call(B, fn, operands(B, args), rng)
    if rng is not None:
        B.rng = out.pop()
    # A tuple of results, or the single result
    return out if isinstance(node.meta['val'], (tuple, list)) else out[0]


@lowers(torch.ops.higher_order.hints_wrapper)
def hints_wrapper(B, node, fn, args, kwargs, hints):
    # `kwargs` is always empty: `HintsWrapper` rejects a non-empty one.
    return inlined(B, node, fn, args)


@lowers(torch.ops.higher_order.invoke_subgraph)
def invoke_subgraph(B, node, fn, identifier, *args):
    return inlined(B, node, fn, args)


@lowers(torch.ops.higher_order.invoke_quant_packed)
def invoke_quant_packed(B, node, fn, *args, scheme=None, quant_options=None):
    return inlined(B, node, fn, args)


@lowers(torch.ops.higher_order.foreach_map)
def foreach_map(B, node, fn, *args):
    return inlined(B, node, fn, args)


@lowers(torch.ops.higher_order.flex_gemm)
def flex_gemm(B, node, gemm_op, body, args, gemm_kwargs, kernel_options):
    # Following `flex_gemm_dense`: the body is the matrix multiplication and its epilogue.
    return inlined(B, node, body, args)
