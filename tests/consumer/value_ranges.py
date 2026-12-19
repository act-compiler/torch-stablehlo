"""Value ranges, each a (low, high) over a value's elements, as in PyTorch's `ValueRanges`.

`bounded_dynamism` takes the bound of each dynamic dimension from them. `part` is the range of one
entry of a 1-D size operand, from the graph alone, and `extent` is the upper bound of one size,
from its type. The rules follow `torch/utils/_sympy/value_ranges.py`.
"""

import math

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo as shlo

# MLIR's marker of a dynamic dimension, `?`, in a shape
DYNAMIC = ir.ShapedType.get_dynamic_size()
# An unbounded end of a value range
INF = math.inf
# The range of an unbounded value
UNKNOWN = (-INF, INF)
# Ops whose result elements come from the operand of the same index
PASS_THROUGH_OPS = {
    'stablehlo.' + n
    for n in (
        *('broadcast_in_dim', 'convert', 'dynamic_broadcast_in_dim', 'dynamic_gather'),
        *('dynamic_reshape', 'dynamic_slice', 'gather', 'reshape', 'reverse', 'slice'),
        'transpose',
    )
}
# Ops whose result elements come from these operands, as in PyTorch's `where`
UNIONS = {
    'stablehlo.concatenate': slice(None),
    'stablehlo.pad': slice(0, 2),
    'stablehlo.select': slice(1, 3),
}


def shape(value):
    """A tensor value's sizes."""
    return list(ir.RankedTensorType(value.type).shape)


def element(value):
    """A tensor value's element type."""
    return ir.RankedTensorType(value.type).element_type


def part(value, i, spans):
    """The range of entry `i` of 1-D `value`: a constant's or a concatenated piece's, else the whole's."""
    if not isinstance(value.owner, ir.Block):
        op = value.owner.operation
        if op.name == 'stablehlo.constant' and isinstance(element(value), ir.IntegerType):
            values = ir.DenseIntElementsAttr(op.attributes['value'])
            if not values.is_splat:
                return (values[i], values[i])
        if op.name == 'stablehlo.concatenate':
            for piece in op.operands:
                if i < shape(piece)[0]:
                    return part(piece, i, spans)
                i -= shape(piece)[0]
    return span(value, spans)


def span(value, spans):
    """The range of `value`'s elements, memoized in `spans`."""
    if value not in spans:
        low, high = derived(value, spans)
        lo, hi = limits(element(value))
        if low < lo or high > hi:
            # A bool is 0 or 1, and another integer past its type's range may have wrapped.
            low, high = (lo, hi) if hi == 1 else UNKNOWN
        spans[value] = (low, high)
    return spans[value]


def limits(elem):
    """The range of element type `elem`: 0 to 1 for a bool, its type's range for an integer, else any."""
    if not isinstance(elem, ir.IntegerType):
        return UNKNOWN
    if elem.width == 1:
        return (0, 1)
    if elem.is_unsigned:
        return (0, 2**elem.width - 1)
    return (-(2 ** (elem.width - 1)), 2 ** (elem.width - 1) - 1)


def derived(value, spans):
    """The range of `value` by its op's rule: unknown for an argument, a float or an op with no rule."""
    if isinstance(value.owner, ir.Block) or not isinstance(element(value), ir.IntegerType):
        return UNKNOWN
    op = value.owner.operation
    name, args = op.name, list(op.operands)
    if name == 'stablehlo.constant':
        values = ir.DenseIntElementsAttr(op.attributes['value'])
        if values.is_splat:
            values = [ir.IntegerAttr(values.get_splat_value()).value]
        return (min(values), max(values)) if len(values) else UNKNOWN
    if name in ('stablehlo.iota', 'stablehlo.dynamic_iota'):
        return (0, extent(value, ir.IntegerAttr(op.attributes['iota_dimension']).value) - 1)
    if name == 'stablehlo.get_dimension_size':
        d = ir.IntegerAttr(op.attributes['dimension']).value
        n = shape(args[0])[d]
        return (n, n) if n != DYNAMIC else (0, extent(args[0], d))
    if name in PASS_THROUGH_OPS:
        return span(args[ir.OpResult(value).result_number], spans)
    if name in UNIONS:
        return union([span(a, spans) for a in args[UNIONS[name]]])
    if name in ARITHMETIC:
        return ARITHMETIC[name](*(span(a, spans) for a in args))
    if name in ('stablehlo.reduce', 'stablehlo.reduce_window') and len(args) == 2:
        return reduced(op, spans)
    # A compare is 0 or 1 by `span`, as PyTorch's `lt` is.
    return UNKNOWN


def union(ranges):
    return (min(r[0] for r in ranges), max(r[1] for r in ranges))


def times(a, b):
    """`a * b`, where an unbounded end times 0 is 0, as in PyTorch's `safe_mul`."""
    return 0 if a == 0 or b == 0 else a * b


def quotient(a, b):
    """`a / b` rounded toward 0: unbounded for an unbounded `a`, else 0 for an unbounded `b`."""
    q = INF if a in (-INF, INF) else 0 if b in (-INF, INF) else abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def corners(f, a, b):
    """The range of `f` monotone in each operand, as in PyTorch's `coordinatewise_monotone_map`."""
    ends = [f(x, y) for x in a for y in b]
    return (min(ends), max(ends))


def divide(a, b):
    """The range of integer `a / b` rounded toward 0.

    As in PyTorch's `int_truediv`, it is unknown when `b` contains 0 or both are unbounded.
    """
    if b[0] <= 0 <= b[1] or (INF in map(abs, a) and INF in map(abs, b)):
        return UNKNOWN
    return corners(quotient, a, b)


def remainder(a, b):
    """Integer `a % b` with the sign of `a`, below the largest `|b|`, as in PyTorch's C-style
    `mod`."""
    if b[0] <= 0 <= b[1]:
        return UNKNOWN
    if max(map(abs, a)) < min(map(abs, b)):
        return a
    m = max(map(abs, b)) - 1
    return (max(a[0], -m) if a[0] < 0 else 0, min(a[1], m) if a[1] > 0 else 0)


def magnitude(a):
    """`|a|`, from 0 when `a` contains 0, as in PyTorch's `abs`, by `convex_min_zero_map`."""
    ends = sorted(map(abs, a))
    return (0 if a[0] <= 0 <= a[1] else ends[0], ends[1])


# Integer ops by their interval arithmetic, as in PyTorch's `SymPyValueRangeAnalysis`
ARITHMETIC = {
    # `coordinatewise_increasing_map` in each operand
    'stablehlo.add': lambda a, b: (a[0] + b[0], a[1] + b[1]),
    'stablehlo.maximum': lambda a, b: (max(a[0], b[0]), max(a[1], b[1])),
    'stablehlo.minimum': lambda a, b: (min(a[0], b[0]), min(a[1], b[1])),
    'stablehlo.clamp': lambda lo, x, hi: (
        min(max(x[0], lo[0]), hi[0]),
        min(max(x[1], lo[1]), hi[1]),
    ),
    # `decreasing_map`, and subtract as the sum with the negation
    'stablehlo.negate': lambda a: (-a[1], -a[0]),
    'stablehlo.subtract': lambda a, b: (a[0] - b[1], a[1] - b[0]),
    # `mul` by `coordinatewise_monotone_map`
    'stablehlo.multiply': lambda a, b: corners(times, a, b),
    'stablehlo.divide': divide,
    'stablehlo.remainder': remainder,
    'stablehlo.abs': magnitude,
}


def reduced(op, spans):
    """The range of a one-operand reduce or reduce_window by add, maximum or minimum.

    It combines the init with `low` to `high` terms of the operand, with a window's padding terms
    counted as the init.
    """
    body = list(op.regions[0].blocks[0].operations)
    step = body[0].operation.name if len(body) == 2 else None
    operand, start = op.operands
    x, init = span(operand, spans), span(start, spans)
    if op.name == 'stablehlo.reduce':
        dims = list(ir.DenseI64ArrayAttr(op.attributes['dimensions']))
        sizes = [extent(operand, d) for d in dims]
        fixed = [shape(operand)[d] for d in dims]
        low = 0 if DYNAMIC in fixed else math.prod(fixed)
        high = 0 if 0 in sizes else math.prod(sizes)
    else:
        x = union([x, init])
        low = high = math.prod(ir.DenseI64ArrayAttr(op.attributes['window_dimensions']))
    if step == 'stablehlo.add':
        least = min(times(low, x[0]), times(high, x[0]))
        most = max(times(low, x[1]), times(high, x[1]))
        return (init[0] + least, init[1] + most)
    if step == 'stablehlo.maximum':
        return (max(init[0], x[0]) if low else init[0], max(init[1], x[1]))
    if step == 'stablehlo.minimum':
        return (min(init[0], x[0]), min(init[1], x[1]) if low else init[1])
    return UNKNOWN


def extent(value, d):
    """The upper bound of size `d` of `value`: its static size, else its bound, else unbounded."""
    type_ = ir.RankedTensorType(value.type)
    if type_.shape[d] != DYNAMIC:
        return type_.shape[d]
    return shlo.TypeExtensions(type_.encoding).bounds[d] if type_.encoding else INF
