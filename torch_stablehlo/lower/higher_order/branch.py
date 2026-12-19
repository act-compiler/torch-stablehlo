"""The branch ops `cond` and `switch`, lowered to `stablehlo.if` and `stablehlo.case`."""

import torch
from torch.utils._pytree import tree_leaves

from ...builder import region, shlo, size, tensor_type
from ...graph import call
from ...sizes import scalar_dtype
from .. import lowers
from .operands import operands, state


def branches(B, node, build, fns, args):
    """The results of branch op `build(types)`, whose regions are the subgraphs `fns` on `args`."""
    rng = state(B, node)
    # Result types, with a scalar result as a 0-d tensor
    types = [
        tensor_type([size(d) for d in v.shape], v.dtype)
        if isinstance(v, torch.Tensor)
        else tensor_type([], scalar_dtype(v))
        for v in tree_leaves(node.meta['val'])
    ]
    op = build([*types, *([rng.type] if rng is not None else [])])
    values = operands(B, args)
    for r, fn in zip(op.regions, fns, strict=True):
        with region(r):
            shlo.ReturnOp(call(B, fn, values, rng))
    out = list(op.results)
    if rng is not None:
        B.rng = out.pop()
    return out


def scalar(B, a, dtype):
    """A one-element FX node or Python scalar `a` as a 0-d `dtype` value."""
    v = B.v(a) if isinstance(a, torch.fx.Node) else B.scalar(a)
    return B.convert(B.reshape(v, []), dtype)


@lowers(torch.ops.higher_order.cond)
def cond(B, node, pred, true_fn, false_fn, args):
    """`true_fn(*args)` if `pred`, else `false_fn(*args)`, following `cond_op_dense`."""
    p = scalar(B, pred, torch.bool)
    return branches(B, node, lambda t: shlo.IfOp(t, p), [true_fn, false_fn], args)


@lowers(torch.ops.higher_order.switch)
def switch(B, node, index, fns, args):
    """`fns[index](*args)`, following `switch_op_dense`, where the graph clamps `index`."""
    i = scalar(B, index, torch.int32)
    return branches(B, node, lambda t: shlo.CaseOp(t, i, len(fns)), fns, args)
