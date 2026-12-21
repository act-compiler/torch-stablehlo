"""The emitter: a Core ATen program as one StableHLO `@main` function.

`emit` binds the arguments and results of `@main`, and lowers the live FX nodes with
`graph.lower_graph`. Effect tokens are neither arguments nor results, and runtime asserts, which
feed no output, are dropped. A symbolic scalar input and a Python or symbolic scalar output are
0-dim tensors, and a `None` output has no result.
"""

from dataclasses import dataclass

import torch
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import chlo, func
from jax.extend.mlir.dialects import stablehlo as shlo
from torch.export.graph_signature import ConstantArgument, InputKind, OutputKind

from .builder import Builder, size, tensor_type, unpack_fp4, unpacked_fp4_type
from .dtypes import FP4
from .graph import is_random, lower_graph, nodes_of, topological_order, unlowered
from .sizes import SCALARS, scalar_dtype, shape_of

IN_KINDS = {
    InputKind.PARAMETER: 'parameter',
    InputKind.BUFFER: 'buffer',
    InputKind.CONSTANT_TENSOR: 'constant',
    InputKind.USER_INPUT: 'input',
}
OUT_KINDS = {
    OutputKind.USER_OUTPUT: 'output',
    OutputKind.LOSS_OUTPUT: 'loss',
    OutputKind.BUFFER_MUTATION: 'buffer_mutation',
    OutputKind.PARAMETER_MUTATION: 'parameter_mutation',
    OutputKind.USER_INPUT_MUTATION: 'input_mutation',
    OutputKind.GRADIENT_TO_PARAMETER: 'parameter_gradient',
    OutputKind.GRADIENT_TO_USER_INPUT: 'input_gradient',
}
# The wrapper of an op with side effects, such as `aten._print`
EFFECTS = torch.ops.higher_order.with_effects
# The effect op that is a runtime error check
CHECK = torch.ops.aten._linalg_check_errors.default
# The runtime asserts, which feed no output
ASSERTS = {
    torch.ops.aten._assert_async.msg,
    torch.ops.aten._assert_scalar.default,
    torch.ops.aten._assert_tensor_metadata.default,
    torch.ops.aten.sym_constrain_range.default,
    torch.ops.aten.sym_constrain_range_for_size.default,
}


@dataclass(frozen=True)
class Arg:
    """An argument or result of `@main`.

    `kind` is a value of `IN_KINDS` or `OUT_KINDS`, or `rng_state`. `shape` and `dtype` are torch's,
    with `None` for each dynamic dimension.
    """

    name: str
    kind: str
    shape: tuple[int | None, ...]
    dtype: torch.dtype


def typed(name, kind, val, what):
    """The `Arg` and MLIR type of `val`: a tensor, or a Python or symbolic scalar as a 0-dim
    tensor."""
    if isinstance(val, torch.Tensor):
        sizes, dtype = [size(d) for d in val.shape], val.dtype
    elif isinstance(val, SCALARS):
        sizes, dtype = [], scalar_dtype(val)
    else:
        raise NotImplementedError(
            f'{what} {name} of type {type(val).__name__} is not supported: only tensors and '
            'Python or symbolic scalars can be exported.'
        )
    shape = tuple(s if isinstance(s, int) else None for s in sizes)
    t = tensor_type(sizes, dtype)
    # `@main` takes and returns fp4 unpacked.
    return Arg(name, kind, shape, dtype), unpacked_fp4_type(t) if dtype == FP4 else t


def inputs(program):
    """(spec, placeholder) of each input except effect tokens and constant inputs, on whose values
    `torch.export` specializes the graph."""
    holders = [n for n in program.graph.nodes if n.op == 'placeholder']
    pairs = zip(program.graph_signature.input_specs, holders, strict=True)
    return [
        (spec, node)
        for spec, node in pairs
        if spec.kind != InputKind.TOKEN and not isinstance(spec.arg, ConstantArgument)
    ]


def outputs(program):
    """(spec, value) of each output except effect tokens: a node, a Python scalar, or None."""
    outs = program.graph.output_node().args[0]
    pairs = zip(program.graph_signature.output_specs, outs, strict=True)
    return [(spec, node) for spec, node in pairs if spec.kind != OutputKind.TOKEN]


def signature(program):
    """The arguments and results of `@main` as `Arg`s, in order, and the argument types."""
    args, results, types, count = [], [], [], 0
    for spec, node in inputs(program):
        if spec.kind == InputKind.CUSTOM_OBJ:
            raise NotImplementedError(
                f'Input {node.name}, a TorchBind object, is not supported: StableHLO has no opaque '
                'type.'
            )
        if spec.kind not in IN_KINDS:
            raise NotImplementedError(
                f'Input {node.name} of kind {spec.kind.name} is not supported.'
            )
        name = spec.arg.name if spec.kind == InputKind.USER_INPUT else spec.target
        a, t = typed(name, IN_KINDS[spec.kind], node.meta['val'], 'Input')
        args.append(a)
        types.append(t)
    # An input gradient's target is AOTAutograd's name for the i-th input, `arg<i>_1`.
    traced = {f'arg{i}_1': s.arg.name for i, s in enumerate(program.graph_signature.input_specs)}
    for spec, value in outputs(program):
        if spec.kind not in OUT_KINDS:
            raise NotImplementedError(f'An output of kind {spec.kind.name} is not supported.')
        # `output<i>` is the i-th user output, counting the loss.
        if spec.kind in (OutputKind.USER_OUTPUT, OutputKind.LOSS_OUTPUT):
            name, count = f'output{count}', count + 1
        elif spec.kind == OutputKind.GRADIENT_TO_USER_INPUT:
            name = traced[spec.target]
        else:
            name = spec.target
        # A `None` output has no result, but its index still counts.
        if value is None:
            continue
        val = value.meta['val'] if isinstance(value, torch.fx.Node) else value
        results.append(typed(name, OUT_KINDS[spec.kind], val, 'Output')[0])
    return args, results, types


def emit(program):
    """The StableHLO text of `program`, and its arguments and results as `Arg`s."""
    outs = [v for _, v in outputs(program) if v is not None]
    nodes = topological_order(program.graph, nodes_of(outs))
    # Live ops without a lowering, each effect op named by the op it wraps
    effects = [n for n in program.graph.nodes if n.target is EFFECTS and n.args[1] is not CHECK]
    missing = [(n, t) for n, t in unlowered(nodes) if t is not EFFECTS]
    missing += [(n, n.args[1]) for n in effects]
    found = {}
    for node, target in missing:
        count, first = found.get(target, (0, node.name))
        found[target] = (count + 1, first)
    if found:
        lines = [f'{t}: {c} node(s), first {first}' for t, (c, first) in found.items()]
        raise NotImplementedError('These ops have no lowering:\n' + '\n'.join(lines))
    # A side effect that feeds no output would be dropped.
    live = set(nodes)
    for n in program.graph.nodes:
        if n.op != 'call_function' or n in live or n.target is EFFECTS or n.target in ASSERTS:
            continue
        if n.is_impure(impure_random=False):
            raise NotImplementedError(
                f'{n.target} at node {n.name} is not supported: its side effect feeds no output, '
                'so the export would drop it. Return a value that depends on it.'
            )
    holders = [node for _, node in inputs(program)]
    seeded = any(is_random(n) for n in nodes)
    # An MLIR context with the func, StableHLO, and CHLO dialects loaded
    # The only private jaxlib API in use: its dialect registry
    from jaxlib.mlir._mlir_libs import _jax_mlir_ext

    ctx = ir.Context()
    registry = ir.DialectRegistry()
    _jax_mlir_ext.register_dialects(registry)
    ctx.append_dialect_registry(registry)
    ctx.load_all_available_dialects()
    shlo.register_dialect(ctx)
    chlo.register_dialect(ctx)
    with ctx, ir.Location.unknown():
        args, results, types = signature(program)
        if seeded:
            state = Arg('rng_state', 'rng_state', (2,), torch.uint64)
            args, results = [*args, state], [*results, state]
            types = [*types, tensor_type([2], torch.uint64)]
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            main = func.FuncOp('main', ir.FunctionType.get(types, []))
        block = main.add_entry_block()
        with ir.InsertionPoint(block):
            # Each fp4 argument is packed back into bytes.
            values = [
                shlo.BitcastConvertOp(tensor_type(shape_of(v)[:-1], FP4), v).result
                if a.dtype == FP4
                else v
                for v, a in zip(block.arguments, args)
            ]
            bound = dict(zip(holders, values))
            rng = block.arguments[len(holders)] if seeded else None
            returned = lower_graph(Builder(), program.graph, bound, outs, rng)
            for v, r in zip(returned, results, strict=True):
                if v.type != tensor_type(r.shape, r.dtype):
                    raise NotImplementedError(
                        f'The lowering of {r.name} returns {v.type}, but PyTorch declares '
                        f'{tensor_type(r.shape, r.dtype)}.'
                    )
            returned = [unpack_fp4(v) if r.dtype == FP4 else v for v, r in zip(returned, results)]
            func.ReturnOp(returned)
        # Unread weights, buffers, and constants, but no inputs, leave the arguments of `@main`.
        unread = [
            i
            for i, (v, a) in enumerate(zip(block.arguments, args))
            if a.kind != 'input' and not list(v.uses)
        ]
        for i in reversed(unread):
            block.erase_argument(i)
        args = [a for i, a in enumerate(args) if i not in unread]
        kept = ir.FunctionType.get([v.type for v in block.arguments], [v.type for v in returned])
        main.attributes['function_type'] = ir.TypeAttr.get(kept)
        module.operation.verify()
        return module.operation.get_asm(enable_debug_info=False), args, results
