"""Data-movement collectives: all-gather, all-to-all, broadcast, wait, and point-to-point."""

import torch

from ...builder import dtype_of, shape_of, shlo, tensor_type
from .. import lowers
from .groups import groups, world


def gathered(B, v, ranks, sizes):
    """All-gather of `v`, or of a 0-d `v` as `[1]`, over `ranks` along dim 0 to shape `sizes`."""
    v = v if shape_of(v) else B.reshape(v, [1])
    out = tensor_type(sizes, dtype_of(v))
    return shlo.AllGatherOp([out], [v], 0, groups(ranks)).results[0]


@lowers(
    torch.ops._c10d_functional.all_gather_into_tensor.default,
    torch.ops._c10d_functional_autograd.all_gather_into_tensor.default,
)
def all_gather_into_tensor(B, node, x, group_size, group):
    return gathered(B, B.v(x), world(B, group), B.out(node)[0])


@lowers(torch.ops._c10d_functional.all_gather_into_tensor_coalesced.default)
def all_gather_into_tensor_coalesced(B, node, xs, group_size, group):
    ranks = world(B, group)
    return [gathered(B, B.v(x), ranks, B.out(node, i)[0]) for i, x in enumerate(xs)]


def exchanged(B, v, ranks, split, concat, sizes):
    """All-to-all of `v` over `ranks`, split along `split` and concatenated along `concat`."""
    out = tensor_type(sizes, dtype_of(v))
    op = shlo.AllToAllOp([v], split, concat, len(ranks), groups(ranks), results=[out])
    return op.results[0]


@lowers(
    torch.ops._c10d_functional.all_to_all_single.default,
    torch.ops._c10d_functional_autograd.all_to_all_single.default,
)
def all_to_all_single(B, node, x, out_splits, in_splits, group):
    ranks = world(B, group)
    rows = B.shape(x)[0]
    # Only equal splits: unequal split sizes can differ between ranks.
    even = isinstance(rows, int) and rows % len(ranks) == 0
    block = rows // len(ranks) if even else None
    for splits in (out_splits, in_splits):
        if splits and (len(splits) != len(ranks) or any(s != block for s in splits)):
            even = False
    if not even:
        raise NotImplementedError(
            f'{node.target} with split sizes {list(out_splits)} and {list(in_splits)} over '
            f'{rows} rows is not supported: StableHLO all_to_all splits into equal blocks, and '
            'unequal split sizes can differ between ranks. Use equal split sizes.'
        )
    return exchanged(B, B.v(x), ranks, 0, 0, B.out(node)[0])


@lowers(torch.ops._dtensor.shard_dim_alltoall.default)
def shard_dim_alltoall(B, node, x, gather_dim, shard_dim, group):
    rank = len(B.shape(x))
    sizes = B.out(node)[0]
    return exchanged(B, B.v(x), world(B, group), shard_dim % rank, gather_dim % rank, sizes)


@lowers(torch.ops._c10d_functional.broadcast.default)
def broadcast(B, node, x, src, group):
    ranks = world(B, group)
    # The first rank of each group is the broadcast source.
    order = [ranks[src], *ranks[:src], *ranks[src + 1 :]]
    v = B.v(x)
    return shlo.CollectiveBroadcastOp([v], groups(order), results=[v.type]).results[0]


@lowers(torch.ops._c10d_functional.wait_tensor.default)
def wait_tensor(B, node, x):
    return B.v(x)


@lowers(
    torch.ops._c10d_functional.isend.default,
    torch.ops._c10d_functional.irecv.default,
    torch.ops._c10d_functional.batch_p2p_ops.default,
)
def point_to_point(B, node, *args):
    raise NotImplementedError(
        f'{node.target} is not supported: its peer is specific to this rank, but StableHLO '
        "collective_permute needs every rank's source-target pair. Use a collective over all "
        'ranks.'
    )
