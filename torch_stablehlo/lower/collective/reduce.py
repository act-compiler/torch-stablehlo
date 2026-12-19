"""Reduction collectives: all-reduce and reduce-scatter, computed in the input dtype."""

import torch

from ...builder import dtype_of, shlo, tensor_type
from .. import lowers
from .groups import averaged, combine, computation, groups, world


def all_reduced(B, v, kind, ranks):
    """`v` reduced by c10d reduce op `kind` over `ranks`."""
    combine_op = computation(B, kind)
    op = shlo.AllReduceOp([v.type], [v], groups(ranks))
    combine(op, combine_op, dtype_of(v))
    return averaged(B, op.results[0], kind, len(ranks))


@lowers(torch.ops._c10d_functional.all_reduce.default)
def all_reduce(B, node, x, kind, group):
    return all_reduced(B, B.v(x), kind, world(B, group))


@lowers(torch.ops._c10d_functional.all_reduce_coalesced.default)
def all_reduce_coalesced(B, node, xs, kind, group):
    ranks = world(B, group)
    return [all_reduced(B, B.v(x), kind, ranks) for x in xs]


def reduce_scattered(B, v, kind, ranks, sizes):
    """Reduce-scatter of `v` by `kind` over `ranks` along dim 0, to shape `sizes`."""
    combine_op = computation(B, kind)
    op = shlo.ReduceScatterOp(tensor_type(sizes, dtype_of(v)), v, 0, groups(ranks))
    combine(op, combine_op, dtype_of(v))
    return averaged(B, op.result, kind, len(ranks))


@lowers(
    torch.ops._c10d_functional.reduce_scatter_tensor.default,
    torch.ops._c10d_functional_autograd.reduce_scatter_tensor.default,
)
def reduce_scatter_tensor(B, node, x, kind, group_size, group):
    return reduce_scattered(B, B.v(x), kind, world(B, group), B.out(node)[0])


@lowers(torch.ops._c10d_functional.reduce_scatter_tensor_coalesced.default)
def reduce_scatter_tensor_coalesced(B, node, xs, kind, group_size, group):
    ranks = world(B, group)
    return [reduce_scattered(B, B.v(x), kind, ranks, B.out(node, i)[0]) for i, x in enumerate(xs)]
