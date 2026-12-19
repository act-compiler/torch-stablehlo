"""The consumer pass for collectives: each collective that XLA CPU rejects, as an all-gather.

The harness runs it after `bounded_dynamism`, once every size is static. A `collective_broadcast`
is rewritten to select the block of each group's first replica, the broadcast source. A bitwise
`all_reduce` is rewritten to combine the gathered blocks in replica order.
"""

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo as shlo

# The all-reduce computations that XLA CPU rejects, and their elementwise ops
BITWISE = {'stablehlo.and': shlo.AndOp, 'stablehlo.or': shlo.OrOp, 'stablehlo.xor': shlo.XorOp}


def run(module):
    """Rewrite each unsupported collective of `module` in place."""
    with module.context, ir.Location.unknown(module.context):
        found = []

        def visit(op):
            if op.name == 'stablehlo.collective_broadcast' or computation(op) in BITWISE:
                found.append(op)
            return ir.WalkResult.ADVANCE

        module.operation.walk(visit)
        for op in found:
            with ir.InsertionPoint(op):
                out = rewritten(op)
            op.results[0].replace_all_uses_with(out)
            op.erase()
        module.operation.verify()


def computation(op):
    """The name of the op in the computation of a one-operand `all_reduce`, else None."""
    if op.name != 'stablehlo.all_reduce' or len(op.operands) != 1:
        return None
    return next(iter(op.regions[0].blocks[0].operations)).name


def rewritten(op):
    """Collective `op` as an all-gather of each replica's block, then the source's block or the
    combined blocks."""
    x, groups = op.operands[0], op.attributes['replica_groups']
    type_ = ir.RankedTensorType(x.type)
    sizes, elem = list(type_.shape), type_.element_type
    count = ir.DenseIntElementsAttr(groups).type.shape[1]
    # Each replica's operand as one block along dimension 0
    one = shlo.ReshapeOp(ir.RankedTensorType.get([1, *sizes], elem), x).result
    every = ir.RankedTensorType.get([count, *sizes], elem)
    blocks = shlo.AllGatherOp([every], [one], 0, groups).results[0]

    def block(i):
        ends = [i + 1, *sizes]
        part = shlo.SliceOp(blocks, [i] + [0] * len(sizes), ends, [1] * len(ends)).result
        return shlo.ReshapeOp(type_, part).result

    if op.name == 'stablehlo.collective_broadcast':
        return block(0)
    out = block(0)
    for i in range(1, count):
        out = BITWISE[computation(op)](out, block(i)).result
    return out
