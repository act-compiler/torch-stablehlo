"""The consumer pass that legalizes dynamic ops to XLA's bounded dynamism.

The harness runs it after refining the arguments of `@main` to the shapes of the given arrays. Each
dynamic op is rewritten to its static counterpart at the upper bounds of its sizes, from
`value_ranges`, followed by `set_dimension_size`. An f16 dot accumulated in f32 is rewritten to an
f32 dot. The pass raises `NotImplementedError` for a dynamic dimension without a derivable bound.
"""

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo as shlo

from .ir_builders import constant, converted, create, entry, head, tensor
from .value_ranges import ARITHMETIC, DYNAMIC, INF, element, extent, part, shape

# The dynamic ops that it rewrites, and their static counterparts
STATIC = {
    'stablehlo.dynamic_iota': 'iota',
    'stablehlo.dynamic_broadcast_in_dim': 'broadcast_in_dim',
    'stablehlo.dynamic_reshape': 'reshape',
    'stablehlo.dynamic_gather': 'gather',
}

# Elementwise ops and `reduce`, whose dynamic dimensions take an operand's bounds
KEEPS = {
    *ARITHMETIC,
    'stablehlo.reduce',
    *('stablehlo.' + n for n in ('compare', 'complex', 'convert', 'imag', 'real', 'select')),
}


def run(module):
    """Rewrite each unsupported form of `module` in place, raising for a dynamic dimension without a
    bound."""
    with module.context, ir.Location.unknown(module.context):
        found, loose, funcs = [], [], []

        def visit(op):
            if op.name == 'func.func':
                funcs.append(op)
            if op.name in STATIC or is_f16_dot(op) or (op.name in KEEPS and loosened(op)):
                found.append(op)
            elif sourced(op):
                loose.append(op)
            return ir.WalkResult.ADVANCE

        module.operation.walk(visit)
        if loose:
            raise NotImplementedError(
                f'bounded_dynamism: a dynamic dimension without a derivable bound: {head(loose[0])}'
            )
        # Each value's range, computed on demand
        spans = {}
        for op in found:
            if op.name in STATIC:
                static(op, spans)
            elif op.name in KEEPS:
                bounded(op)
            else:
                widened(op)
        # Each function's result types, updated to its returned values
        for fn in funcs:
            ret = list(fn.regions[0].blocks[0].operations)[-1]
            type_ = ir.FunctionType(ir.TypeAttr(fn.attributes['function_type']).value)
            type_ = ir.FunctionType.get(type_.inputs, [v.type for v in ret.operands])
            fn.attributes['function_type'] = ir.TypeAttr.get(type_)
        module.operation.verify()


# Graph helpers


def dynamic(value):
    """Whether `value` is a tensor with a dynamic dimension."""
    return isinstance(value.type, ir.RankedTensorType) and DYNAMIC in value.type.shape


def sourced(op):
    """Whether `op` has a dynamic dimension in a result or region argument but none in an operand:
    a size that no scalar of the graph computes, such as an input's."""
    values = [a for r in op.regions for b in r.blocks for a in b.arguments]
    return any(map(dynamic, [*values, *op.results])) and not any(map(dynamic, op.operands))


def loosened(op):
    """Whether `op` has one result, with a dynamic dimension and no bounds."""
    (out, *rest) = op.results
    return dynamic(out) and not rest and not ir.RankedTensorType(out.type).encoding


def bounded(op):
    """Give the result of `op`, one of `KEEPS`, the bounds of an operand with the same dynamic
    dimensions, if any operand has bounds."""
    out = op.results[0]
    reduced = ir.DenseI64ArrayAttr(op.attributes['dimensions']) if op.regions else ()
    for v in op.operands:
        type_ = ir.RankedTensorType(v.type)
        dims = [d for d in range(type_.rank) if d not in reduced]
        if type_.encoding and [type_.shape[d] for d in dims] == shape(out):
            bounds = shlo.TypeExtensions(type_.encoding).bounds
            at = shlo.TypeExtensions.get([bounds[d] for d in dims])
            out.set_type(ir.RankedTensorType.get(shape(out), element(out), at))
            return


def sized(value, type_, sizes, ip):
    """Static `value`, shaped at the bounds of `type_`, given the type `type_` by one
    `set_dimension_size` per dynamic dimension, with the sizes in `sizes`."""
    full = ir.RankedTensorType(type_)
    dims, bounds = list(shape(value)), [DYNAMIC] * full.rank
    i32 = ir.IntegerType.get_signless(32)
    for d, s in enumerate(full.shape):
        if s != DYNAMIC:
            continue
        dims[d], bounds[d] = DYNAMIC, shape(value)[d]
        at = shlo.TypeExtensions.get(bounds)
        step = ir.RankedTensorType.get(dims, full.element_type, at)
        size = converted(sizes[d], i32, ip)
        dimension = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), d)
        value = create('set_dimension_size', step, [value, size], ip, dimension=dimension)
    return value


# Dynamic ops


def static(op, spans):
    """Replace dynamic `op` by its static counterpart at the bounds of its sizes, then set its sizes."""
    ip = ir.InsertionPoint(op)
    out = op.results[0]
    stem, type_ = STATIC[op.name], ir.RankedTensorType(out.type)
    if stem == 'gather':
        value, sizes = gathered(op, ip, spans)
    else:
        asked = op.operands[-1]
        dims = [
            n if n != DYNAMIC else bound(op, asked, d, spans) for d, n in enumerate(type_.shape)
        ]
        sizes = [entry(asked, d, ip) if n == DYNAMIC else None for d, n in enumerate(type_.shape)]
        keep = {
            'iota': ['iota_dimension'],
            'broadcast_in_dim': ['broadcast_dimensions'],
            'reshape': [],
        }
        attrs = {k: op.attributes[k] for k in keep[stem]}
        value = create(stem, tensor(dims, type_.element_type), op.operands[:-1], ip, **attrs)
    out.replace_all_uses_with(sized(value, type_, sizes, ip))
    spans.pop(out, None)
    op.erase()


def gathered(op, ip, spans):
    """Dynamic gather `op` at the bounds of its slice sizes, and the sizes of its result.

    Each start index is clamped as a gather with the requested slice sizes would clamp it. The
    operand is padded past its end by the bound of each dynamic slice, so the static gather's own
    clamp leaves the index unchanged. A dynamic operand dimension is taken whole at its bound, with
    no start past its size. A dynamic batch dimension of the start indices is taken at its bound,
    and its size is set on the result.
    """
    operand, starts, asked = op.operands
    out = ir.RankedTensorType(op.results[0].type)
    nums = shlo.GatherDimensionNumbers(op.attributes['dimension_numbers'])
    whole = [extent(operand, d) for d in range(len(shape(operand)))]
    # The result dimension of each operand dimension that the slices keep
    kept = set(nums.collapsed_slice_dims) | set(nums.operand_batching_dims)
    offsets = iter(nums.offset_dims)
    places = {d: next(offsets) for d in range(len(whole)) if d not in kept}
    # The dimension of the start indices for each batch dimension
    rows = [d for d in range(len(shape(starts))) if d != nums.index_vector_dim]
    batch = dict(zip([r for r in range(out.rank) if r not in nums.offset_dims], rows, strict=True))
    if INF in (*whole, *(extent(starts, d) for d in rows)):
        raise NotImplementedError(
            f'bounded_dynamism: a dynamic gather of an unbounded operand or batch: {head(op)}'
        )
    # The result's sizes, each dynamic one at the bound of its slice size or batch
    dims, sizes = list(out.shape), [None] * out.rank
    for r, d in batch.items():
        if dims[r] == DYNAMIC:
            dims[r] = extent(starts, d)
            sizes[r], starts = filled(starts, d, dims[r], element(starts), ip)
    for d, r in places.items():
        if dims[r] == DYNAMIC:
            dims[r] = bound(op, asked, d, spans)
    slices = [dims[places[d]] if d in places else min(whole[d], 1) for d in range(len(whole))]
    # The requested slice size of each operand dimension behind a dynamic result dimension
    wanted = {d: entry(asked, d, ip) for d, r in places.items() if out.shape[r] == DYNAMIC}
    # Each start index at most its dimension's size less the requested slice size
    type_ = element(starts)
    scalar = tensor([], type_)
    ends = [constant(scalar, w, ip) for w in whole]
    for d, n in enumerate(shape(operand)):
        if n == DYNAMIC:
            ends[d], operand = filled(operand, d, whole[d], type_, ip)
    room = [
        create('subtract', scalar, [ends[d], converted(wanted[d], type_, ip)], ip)
        if d in wanted
        else constant(scalar, whole[d] - slices[d], ip)
        for d in nums.start_index_map
    ]
    if nums.index_vector_dim < ir.RankedTensorType(starts.type).rank:
        parts = [create('reshape', tensor([1], type_), [r], ip) for r in room]
        room = [shlo.ConcatenateOp(parts, 0, ip=ip).result if len(parts) > 1 else parts[0]]
        axes = [nums.index_vector_dim]
    else:
        axes = []
    axes = ir.DenseI64ArrayAttr.get(axes)
    limit = create('broadcast_in_dim', starts.type, room, ip, broadcast_dimensions=axes)
    starts = create('clamp', starts.type, [constant(scalar, 0, ip), starts, limit], ip)
    # The operand padded past its end by the bound of each dynamic slice
    high = [b if d in wanted else 0 for d, b in enumerate(slices)]
    pad = {
        'edge_padding_low': ir.DenseI64ArrayAttr.get([0] * len(whole)),
        'edge_padding_high': ir.DenseI64ArrayAttr.get(high),
        'interior_padding': ir.DenseI64ArrayAttr.get([0] * len(whole)),
    }
    padded = tensor([w + h for w, h in zip(whole, high)], element(operand))
    zero = constant(tensor([], element(operand)), 0, ip)
    operand = create('pad', padded, [operand, zero], ip, **pad)
    value = create(
        'gather',
        tensor(dims, out.element_type),
        [operand, starts],
        ip,
        dimension_numbers=op.attributes['dimension_numbers'],
        slice_sizes=ir.DenseI64ArrayAttr.get(slices),
        indices_are_sorted=ir.BoolAttr.get(False),
    )
    for d, size in wanted.items():
        sizes[places[d]] = size
    return value, sizes


def filled(value, d, high, type_, ip):
    """Dynamic dimension `d` of `value` as a scalar of type `type_`, and `value` with that
    dimension set to its bound `high`."""
    i32 = tensor([], ir.IntegerType.get_signless(32))
    dimension = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), d)
    size = create('get_dimension_size', i32, [value], ip, dimension=dimension)
    dims = shape(value)
    dims[d] = high
    bounds = [extent(value, e) if n == DYNAMIC else DYNAMIC for e, n in enumerate(dims)]
    at = shlo.TypeExtensions.get(bounds) if DYNAMIC in dims else None
    fixed = ir.RankedTensorType.get(dims, element(value), at)
    whole = [value, constant(i32, high, ip)]
    value = create('set_dimension_size', fixed, whole, ip, dimension=dimension)
    return converted(size, type_, ip), value


def bound(op, asked, d, spans):
    """The upper bound of entry `d` of `op`'s size operand `asked`, raising if it is unbounded."""
    high = part(asked, d, spans)[1]
    if high == INF:
        raise NotImplementedError(f'bounded_dynamism: no bound for dynamic size {d}: {head(op)}')
    return max(int(high), 0)


# f16 dots


def is_f16_dot(op):
    """Whether `op` is a dot of f16 operands whose algorithm accumulates in f32."""
    if op.name != 'stablehlo.dot_general' or 'algorithm' not in op.attributes:
        return False
    algorithm = shlo.DotAlgorithm(op.attributes['algorithm'])
    f16, f32 = ir.F16Type.get(), ir.F32Type.get()
    return (
        algorithm.lhs_precision_type == f16
        and algorithm.rhs_precision_type == f16
        and algorithm.accumulation_type == f32
    )


def widened(op):
    """Replace f16 dot `op` by a dot of f32 operands into f32, converted back to f16."""
    ip = ir.InsertionPoint(op)
    f32 = ir.F32Type.get()
    out = op.results[0]
    type_ = ir.RankedTensorType(out.type)
    wide = ir.RankedTensorType.get(type_.shape, f32, type_.encoding)
    attrs = {name: op.attributes[name] for name in op.attributes}
    attrs['algorithm'] = shlo.DotAlgorithm.get(f32, f32, f32, 1, 1, 1, False)
    operands = [converted(v, f32, ip) for v in op.operands]
    value = create('dot_general', wide, operands, ip, **attrs)
    out.replace_all_uses_with(converted(value, type_.element_type, ip))
    op.erase()
