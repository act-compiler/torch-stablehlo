"""Lowering an op by tracing a PyTorch function that defines it, as JAX's `mlir.lower_fun` does.

`lower_fun` traces the function on the fake tensors of the node's arguments, decomposes it as the
program is decomposed, and lowers the resulting graph inline. `lower_fun_opmath` does so in the
opmath type, as for a backward op defined by the `autograd_gradient` of its forward op.
"""

import torch
from torch._guards import detect_fake_mode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_flatten, tree_leaves, tree_map_only, tree_unflatten

from .. import decomp, graph
from ..builder import opmath
from .values import array


def traced(fn, vals, table):
    """`fn` traced on fake tensors `vals` into a Core ATen graph by `table`, with its mutations
    functionalized."""
    with detect_fake_mode(vals):
        gm = make_fx(fn, decomposition_table=table)(*vals)
        ops = [n.target for n in gm.graph.nodes if isinstance(n.target, torch._ops.OpOverload)]
        if any(op._schema.is_mutable for op in ops):
            gm = make_fx(torch.func.functionalize(gm), decomposition_table=table)(*vals)
    # Each `lift_fresh_copy` of a constant is replaced by the constant.
    for n in list(gm.graph.nodes):
        if n.target == torch.ops.aten.lift_fresh_copy.default:
            n.replace_all_uses_with(n.args[0])
            gm.graph.erase_node(n)
    return gm


def lower_fun(B, node, fn, args, made=()):
    """`fn(*args, *made)` lowered inline, structured as `node`'s result.

    The FX nodes in `args` stand for their values, and each of `made` is a (value, fake tensor) pair.
    """
    leaves, spec = tree_flatten(args)
    nodes = [a for a in leaves if isinstance(a, torch.fx.Node)]

    def run(*ts):
        given = iter(ts)
        filled = [next(given) if isinstance(a, torch.fx.Node) else a for a in leaves]
        return fn(*tree_unflatten(filled, spec), *given)

    if B.table is None:
        B.table = decomp.table()
    gm = traced(run, [*(a.meta['val'] for a in nodes), *(val for _, val in made)], B.table)
    outs = graph.results(gm.graph)
    missing = {
        str(t) for _, t in graph.unlowered(graph.topological_order(gm.graph, graph.nodes_of(outs)))
    }
    if missing:
        raise NotImplementedError(
            f'{node.target} is not supported: the function that defines it contains ops with no '
            f'lowering ({", ".join(sorted(missing))}).'
        )
    holders = [n for n in gm.graph.nodes if n.op == 'placeholder']
    values = [*map(B.v, nodes), *(v for v, _ in made)]
    bound = dict(zip(holders, values, strict=True))
    # Constants that the trace created, such as `torch.tensor(-inf)`
    for n in gm.graph.nodes:
        if n.op == 'get_attr':
            t = getattr(gm, n.target)
            bound[n] = array(t.cpu().numpy(), t.dtype)
    # A result that `node` declares as None stays None.
    got = iter(graph.lower_graph(B, gm.graph, bound, [o for o in outs if o is not None]))
    results = [None if o is None else next(got) for o in outs]
    return tree_unflatten(results, tree_flatten(node.meta['val'])[1])


def lower_fun_opmath(B, node, fn, args, made=()):
    """`lower_fun` in the opmath type: each bf16 or f16 argument converted to f32, each result
    rounded once, and None where `node` declares None."""
    declared = tree_leaves(node.meta['val'])

    def run(*args):
        outs = tree_leaves(fn(*tree_map_only(torch.Tensor, lambda t: t.to(opmath(t.dtype)), args)))
        return [None if d is None else o.to(d.dtype) for d, o in zip(declared, outs, strict=True)]

    return lower_fun(B, node, run, args, made)


def autograd_gradient(fn, xs, g):
    """The gradient of `fn(*xs)` with respect to each of `xs`, given output gradient `g`, by autograd."""
    with torch.enable_grad():
        xs = [x.detach().requires_grad_() for x in xs]
        return torch.autograd.grad(fn(*xs), xs, g, allow_unused=True, materialize_grads=True)
