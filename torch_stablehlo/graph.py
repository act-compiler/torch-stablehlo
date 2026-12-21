"""Lowering of an FX graph: the program's graph into `@main`, or a higher-order op's subgraph.

`topological_order` orders the live nodes by the graph's structure alone. `lower_graph` lowers
them at the insertion point and threads the RNG state through the random ops.
"""

import torch
from torch._guards import detect_fake_mode
from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
from torch.fx.experimental.symbolic_shapes import CallMethodKey, ConvertIntKey
from torch.utils._pytree import SequenceKey, tree_leaves

from . import lower
from .builder import element_type
from .dtypes import BITS, DATA_MOVEMENT_OPS, FP4, FP4_OPS, I64
from .sizes import F64, SYMBOLIC

# Wrappers of a mutable op in functional form, whose semantics only that op defines
FUNCTIONALIZED = (
    torch.ops.higher_order.auto_functionalized,
    torch.ops.higher_order.auto_functionalized_v2,
)
# Wrappers of a Triton kernel launch, whose semantics only the kernel defines
TRITON = (
    torch.ops.higher_order.triton_kernel_wrapper_functional,
    torch.ops.higher_order.triton_kernel_wrapper_mutation,
)


def module(a):
    """The attribute that `get_attr` node `a` names."""
    return getattr(a.graph.owning_module, a.target)


def subgraphs(node):
    """The GraphModules that the `get_attr` inputs of `node` name, such as a higher-order op's branches."""
    named = [module(a) for a in node.all_input_nodes if a.op == 'get_attr']
    return [m for m in named if isinstance(m, torch.fx.GraphModule)]


def results(graph):
    """The output nodes and scalars of FX `graph`."""
    return tree_leaves(graph.output_node().args[0])


def nodes_of(values):
    """The FX nodes among `values`, skipping Python scalars."""
    return [v for v in values if isinstance(v, torch.fx.Node)]


def is_random(node):
    """Whether FX `node` is a random op, or a higher-order op with a random op in a subgraph."""
    if lower.random.draws.seeded(node):
        return True
    return any(
        is_random(n) for m in subgraphs(node) for n in m.graph.nodes if n.op == 'call_function'
    )


def topological_order(graph, outs):
    """The ops that `outs` depend on, in a topological order set by the graph's structure alone.

    Each op follows the ops it depends on, visited in argument order from the outputs, and each
    random op follows the one before it in the graph.
    """
    # The nodes that the outputs depend on
    live, todo = set(), list(outs)
    while todo:
        node = todo.pop()
        if node not in live:
            live.add(node)
            todo.extend(node.all_input_nodes)
    # Random ops keep their program order: each depends on the one before.
    ops = [n for n in graph.nodes if n.op == 'call_function' and n in live]
    seeded = [n for n in ops if is_random(n)]
    before = dict(zip(seeded[1:], seeded[:-1]))
    # Post-order from the outputs, each node's inputs first, in argument order
    seen, order, todo = set(), [], [(n, False) for n in reversed(outs)]
    while todo:
        node, done = todo.pop()
        if done:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            deps = [*node.all_input_nodes, *([before[node]] if node in before else [])]
            todo += [(node, True), *((n, False) for n in reversed(deps))]
    return [n for n in order if n.op == 'call_function']


def named(target):
    """`target` as the missing-lowering error names it: a non-ATen op is followed by two ways to
    give it a decomposition."""
    if isinstance(target, torch._ops.OpOverload) and target.namespace not in ('aten', 'prims'):
        return (
            f'{target} (register its decomposition with torch._decomp.register_decomposition, '
            'or add a custom-op decomposition under torch_stablehlo.lower.custom_ops)'
        )
    return target


def unlowered(nodes):
    """(node, target) of each node in `nodes` or their live subgraphs that has no lowering, with its
    target formatted by `named`."""
    found = []
    for node in nodes:
        if node.target in FUNCTIONALIZED:
            # A functionalized mutable op, named by that op
            found.append((node, named(node.args[0])))
        elif node.target in TRITON:
            fn = kernel_side_table.get_kernel(node.kwargs['kernel_idx'])
            # An autotuner or JIT function wraps the Python function.
            while hasattr(fn, 'fn'):
                fn = fn.fn
            what = (
                f'Triton kernel {fn.__module__}.{fn.__qualname__} (wrap it as a '
                'torch.library.triton_op and register its decomposition)'
            )
            found.append((node, what))
        elif node.target not in lower.LOWER:
            found.append((node, named(node.target)))
        for m in subgraphs(node):
            found += unlowered(topological_order(m.graph, nodes_of(results(m.graph))))
    return found


def binding(B, value, path, sym):
    """The value of unbacked symbol `sym` at `path` in a node's `value`.

    The value is a `(value, dim)` pair, read where it is used, the scalar itself, or None for a
    storage offset, which no shape contains.
    """
    keys = list(path)
    while keys:
        key = keys.pop(0)
        if isinstance(key, CallMethodKey) and key.name == 'storage_offset':
            return None
        if isinstance(key, CallMethodKey) and key.name == 'size' and len(keys) == 1:
            return value, keys[0].idx
        if isinstance(key, ConvertIntKey):
            # A bool, read as its integer symbol
            continue
        if not isinstance(key, SequenceKey):
            raise NotImplementedError(
                f'Reading an unbacked size symbol at path {path} is not supported.'
            )
        value = value[key.idx]
    return B.convert(value, I64 if sym.is_integer else F64)


def bind(B, node, v):
    """Bind each unbound symbol in the value of `node`, to be read from `v` where used: from a
    tensor's symbolic sizes, or from a symbolic scalar itself."""
    val = node.meta['val']
    if isinstance(val, torch.SymInt) or (isinstance(val, SYMBOLIC) and val.node.expr.is_Symbol):
        B.bind(val.node.expr, v)
    if isinstance(val, torch.Tensor):
        for i, d in enumerate(val.shape):
            if isinstance(d, torch.SymInt):
                B.bind(d.node.expr, (v, i))


def lower_graph(B, graph, bound, outs, rng=None):
    """Lower FX `graph` at the insertion point, and return the values of `outs`.

    `bound` maps each placeholder to its value. Given `rng`, the RNG state after the graph's random
    ops is appended to the values. Constants and sizes made here are not reused outside this graph.
    """
    nodes = topological_order(graph, nodes_of(outs))
    saved = B.memo, B.syms, B.rng, B.node
    B.memo, B.syms, B.rng = {}, dict(B.syms), rng
    B.env.update(bound)
    for node, v in bound.items():
        bind(B, node, v)
    for node in nodes:
        B.node = node
        # Each result dtype must have an element type.
        for v in tree_leaves(node.meta['val']):
            if isinstance(v, torch.Tensor):
                element_type(v.dtype)
        # fp4 is raw bytes: only data movement ops and scaled matrix multiplications accept it.
        vals = tree_leaves([node.meta['val'], *(a.meta.get('val') for a in node.all_input_nodes)])
        if node.target not in FP4_OPS and any(getattr(v, 'dtype', None) == FP4 for v in vals):
            raise NotImplementedError(
                f'{node.target} does not support float4_e2m1fn_x2: PyTorch defines no fp4 '
                'arithmetic or cast. View the tensor as uint8, or pass it to a scaled matrix '
                'multiplication.'
            )
        # A bits dtype is raw bits: only the data movement ops accept it.
        bits = [v.dtype for v in vals if getattr(v, 'dtype', None) in BITS]
        if bits and node.target not in DATA_MOVEMENT_OPS:
            raise NotImplementedError(
                f'{node.target} does not support {bits[0]}: PyTorch defines no arithmetic on bits '
                'dtypes. View the tensor as an integer dtype.'
            )
        B.env[node] = lower.LOWER[node.target](B, node, *node.args, **node.kwargs)
        # Each unbacked symbol that the node creates, under the name that the graph's sizes use
        if paths := node.meta.get('unbacked_bindings'):
            env = detect_fake_mode([a.meta.get('val') for a in node.all_input_nodes]).shape_env
            for sym, path in {env.replace(sym): path for sym, path in paths.items()}.items():
                if (value := binding(B, B.env[node], path, sym)) is not None:
                    B.syms[sym] = value
        # Sizes that PyTorch unified with another size record no path.
        bind(B, node, B.env[node])
    values = [B.v(n) if isinstance(n, torch.fx.Node) else B.scalar(n) for n in outs]
    values += [B.rng] if rng is not None else []
    B.memo, B.syms, B.rng, B.node = saved
    return values


def call(B, a, values, rng=None):
    """`lower_graph` of the subgraph that `get_attr` node `a` names, its placeholders bound to
    `values`."""
    graph = module(a).graph
    holders = [n for n in graph.nodes if n.op == 'placeholder']
    return lower_graph(B, graph, dict(zip(holders, values, strict=True)), results(graph), rng)
