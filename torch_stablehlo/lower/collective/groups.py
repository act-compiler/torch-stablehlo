"""A collective's process group as `replica_groups`, and the c10d reduce ops."""

import numpy as np
import torch.distributed as dist
from jax.extend.mlir import ir

from ...builder import dtype_of, region, shape_of, shlo, tensor_type

# The StableHLO op of each c10d reduce op's computation. `avg` sums, then divides.
COMPUTATIONS = {
    'sum': shlo.AddOp,
    'avg': shlo.AddOp,
    'product': shlo.MulOp,
    'min': shlo.MinOp,
    'max': shlo.MaxOp,
    'band': shlo.AndOp,
    'bor': shlo.OrOp,
    'bxor': shlo.XorOp,
}


def world(B, name):
    """The ranks of the initialized process group `name`, which must contain all ranks, in order."""
    target = B.node.target
    if not (dist.is_available() and dist.is_initialized()):
        raise NotImplementedError(
            f'{target} over group {name!r} is not supported: no process group is initialized. '
            'Initialize the process group before calling torch_stablehlo.export.'
        )
    try:
        group = dist.distributed_c10d._resolve_process_group(name)
    except RuntimeError:
        raise NotImplementedError(
            f'{target} over group {name!r} is not supported: no initialized process group has '
            'this name. Call torch_stablehlo.export while the process group exists.'
        ) from None
    ranks, size = dist.get_process_group_ranks(group), dist.get_world_size()
    if ranks != list(range(size)):
        raise NotImplementedError(
            f'{target} over ranks {ranks} of a world of size {size} is not supported: each rank '
            'knows only its own subgroup, so replica_groups would differ between ranks. Use a '
            'process group of all ranks.'
        )
    return ranks


def groups(ranks):
    """`replica_groups` with the single group `ranks`."""
    return ir.DenseIntElementsAttr.get(np.array([ranks], dtype=np.int64))


def computation(B, kind):
    """The StableHLO op of c10d reduce op `kind`'s computation."""
    if kind == 'premul_sum':
        raise NotImplementedError(
            f'{B.node.target} with reduce op premul_sum is not supported: the functional '
            'collective receives the reduce op as a string, without its scale factor.'
        )
    if kind not in COMPUTATIONS:
        raise NotImplementedError(
            f'{B.node.target} with reduce op {kind!r} is not supported: it is not a c10d reduce op.'
        )
    return COMPUTATIONS[kind]


def combine(op, combine_op, dtype):
    """Build `op`'s computation region: `combine_op` of two `dtype` scalars."""
    with region(op.regions[0], *[tensor_type([], dtype)] * 2) as (a, b):
        shlo.ReturnOp([combine_op(a, b).result])


def averaged(B, v, kind, count):
    """`v` divided by `count` for `avg`, else `v`."""
    if kind != 'avg':
        return v
    return shlo.DivOp(v, B.const(count, dtype_of(v), shape_of(v))).result
