"""The consumer pass for grouped matrix multiplications: each `chlo.ragged_dot` as a batched dot.

The harness runs it on each exported module before XLA CPU compiles it. Each row gathers its
group's weight, and a row past the last group gives zeros. The pass raises `NotImplementedError`
for any other ragged dot form.
"""

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import chlo
from jaxlib.mlir.dialects import stablehlo as shlo

from .ir_builders import constant, create, head, tensor
from .value_ranges import element, shape

# Each row's group weight, gathered from the stacked weights
GATHER = (
    '#stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0],'
    ' index_vector_dim = 1>'
)
# The one supported ragged dot: [m, k] rows by [g, k, n] weights, ragged along m
GROUPED = ([], [], [1], [1], [0], [0])


def run(module):
    """Rewrite each grouped matrix multiplication of `module` in place, raising for another form."""
    with module.context, ir.Location.unknown(module.context):
        dots = []

        def visit(op):
            if op.name == 'chlo.ragged_dot':
                dots.append(op)
            return ir.WalkResult.ADVANCE

        module.operation.walk(visit)
        for dot in dots:
            grouped(dot)
        module.operation.verify()


# Graph helpers


def reshaped(value, sizes, ip):
    """`value` reshaped to `sizes`, or `value` itself if already of that shape."""
    if shape(value) == sizes:
        return value
    return create('reshape', tensor(sizes, element(value)), [value], ip)


def compared(lhs, rhs, direction, ip):
    """Elementwise `lhs` `direction` `rhs`, as i1."""
    order = ir.Attribute.parse(f'#stablehlo<comparison_direction {direction}>')
    type_ = tensor(shape(lhs), ir.IntegerType.get_signless(1))
    return create('compare', type_, [lhs, rhs], ip, comparison_direction=order)


def broadcast(value, sizes, dims, ip):
    """`value` broadcast to `sizes`, its dimensions at `dims`."""
    axes = ir.DenseI64ArrayAttr.get(dims)
    return create(
        'broadcast_in_dim', tensor(sizes, element(value)), [value], ip, broadcast_dimensions=axes
    )


def iota(type_, axis, ip):
    """Each position along dimension `axis` of tensor type `type_`."""
    at = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), axis)
    return create('iota', type_, [], ip, iota_dimension=at)


def summed(value, ip):
    """`value` [m, n] summed along its last dimension, giving [m]."""
    elem = element(value)
    scalar = tensor([], elem)
    reduce = shlo.ReduceOp(
        [tensor(shape(value)[:1], elem)],
        [value],
        [constant(scalar, 0, ip)],
        ir.DenseI64ArrayAttr.get([1]),
        ip=ip,
    )
    block = reduce.regions[0].blocks.append(scalar, scalar)
    with ir.InsertionPoint(block) as inner:
        shlo.ReturnOp([create('add', scalar, list(block.arguments), inner)])
    return reduce.results[0]


# Grouped matrix multiplications


def form(dot):
    """A ragged dot's dimension numbers, in `GROUPED`'s order."""
    nums = chlo.RaggedDotDimensionNumbers(dot.attributes['ragged_dot_dimension_numbers'])
    return tuple(
        list(getattr(nums, f'{side}_{kind}_dimensions'))
        for side, kind in (
            ('lhs', 'batching'),
            ('rhs', 'batching'),
            ('lhs', 'contracting'),
            ('rhs', 'contracting'),
            ('lhs', 'ragged'),
            ('rhs', 'group'),
        )
    )


def grouped(dot):
    """Replace ragged dot `dot` by a gather of each row's group weight and a batched dot.

    A row past the last group is read as zeros, so its product is zero.
    """
    rows, stack, counts = dot.operands
    if form(dot) != GROUPED or len(shape(rows)) != 2 or len(shape(stack)) != 3:
        raise NotImplementedError(f'legalize_ragged_dot: unsupported ragged dot form: {head(dot)}')
    ip = ir.InsertionPoint(dot)
    s, k = shape(rows)
    groups = shape(stack)[0]
    type_ = element(counts)
    # Each group's end: the sum of the group sizes up to it, by a triangular mask
    square = tensor([groups, groups], type_)
    upto = compared(iota(square, 1, ip), iota(square, 0, ip), 'LE', ip)
    zero = constant(square, 0, ip)
    ends = summed(
        create('select', square, [upto, broadcast(counts, [groups] * 2, [1], ip), zero], ip), ip
    )
    # Each row's group: the count of group ends at or before it, so the group count past the last
    places = iota(tensor([s, groups], type_), 0, ip)
    ended = compared(broadcast(ends, [s, groups], [1], ip), places, 'LE', ip)
    group = summed(create('convert', tensor([s, groups], type_), [ended], ip), ip)
    n = shape(stack)[2]
    # A row past the last group reads the last group's weight, never out of bounds.
    last = constant(tensor([s], type_), groups - 1, ip)
    index = reshaped(create('minimum', group.type, [group, last], ip), [s, 1], ip)
    picked = create(
        'gather',
        tensor([s, k, n], element(stack)),
        [stack, index],
        ip,
        dimension_numbers=ir.Attribute.parse(GATHER),
        slice_sizes=ir.DenseI64ArrayAttr.get([1, k, n]),
        indices_are_sorted=ir.BoolAttr.get(False),
    )
    # Each row past the last group is read as zeros.
    inside = compared(group, constant(tensor([s], type_), groups, ip), 'LT', ip)
    zeros = constant(ir.RankedTensorType(rows.type), 0, ip)
    rows = create('select', rows.type, [broadcast(inside, [s, k], [0], ip), rows, zeros], ip)
    out = dot.results[0]
    # Each row's weight times the row, contracted over k
    numbers = shlo.DotDimensionNumbers.get(
        lhs_batching_dimensions=[0],
        rhs_batching_dimensions=[0],
        lhs_contracting_dimensions=[1],
        rhs_contracting_dimensions=[1],
    )
    # The ragged dot's result type and precision, with a batch dimension
    precisions = ir.ArrayAttr(dot.attributes['precision_config'])
    each = [shlo.PrecisionAttr.get(chlo.PrecisionAttr(p).value) for p in precisions]
    full = create(
        'dot_general',
        tensor([s, n, 1], element(out)),
        [picked, reshaped(rows, [s, k, 1], ip)],
        ip,
        dot_dimension_numbers=numbers,
        precision_config=ir.ArrayAttr.get(each),
    )
    out.replace_all_uses_with(reshaped(full, [s, n], ip))
    dot.erase()
