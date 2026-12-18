"""Builders of StableHLO ops for the consumer passes, and an op's first line for error messages."""

from jaxlib.mlir import ir

from .value_ranges import element


def head(op):
    """The first line of `op`'s text, naming it and its values."""
    return str(op).splitlines()[0]


def tensor(sizes, elem):
    return ir.RankedTensorType.get(list(sizes), elem)


def create(stem, type_, operands, ip, **attributes):
    """The result of a new `stablehlo.<stem>` op of type `type_`."""
    return ir.Operation.create(
        f'stablehlo.{stem}', [type_], list(operands), attributes, ip=ip
    ).result


def constant(type_, value, ip):
    """A splat constant of type `type_` holding `value`."""
    elem = type_.element_type
    if isinstance(elem, ir.ComplexType):
        # A complex splat from its real and imaginary parts
        half = tensor(type_.shape, ir.ComplexType(elem).element_type)
        return create('complex', type_, [constant(half, value, ip), constant(half, 0, ip)], ip)
    attr = (ir.FloatAttr if isinstance(elem, ir.FloatType) else ir.IntegerAttr).get(elem, value)
    return create('constant', type_, [], ip, value=ir.DenseElementsAttr.get_splat(type_, attr))


def converted(value, elem, ip):
    """`value` converted to element type `elem`, or `value` itself if already of that type."""
    if element(value) == elem:
        return value
    type_ = ir.RankedTensorType(value.type)
    return create(
        'convert', ir.RankedTensorType.get(type_.shape, elem, type_.encoding), [value], ip
    )


def entry(sizes, i, ip):
    """Entry `i` of 1-D `sizes`, as a scalar."""
    one = tensor([1], element(sizes))
    at = {
        'start_indices': ir.DenseI64ArrayAttr.get([i]),
        'limit_indices': ir.DenseI64ArrayAttr.get([i + 1]),
        'strides': ir.DenseI64ArrayAttr.get([1]),
    }
    return create(
        'reshape', tensor([], element(sizes)), [create('slice', one, [sizes], ip, **at)], ip
    )
