"""Functional collectives over all ranks, with each rank as one XLA CPU replica."""

import pytest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch.export import Dim

from tests.harness import F32, I64_ONLY, Case, Fn, inputs, ints, randn, run_on_device

REDUCE = [
    Case(
        'all_reduce_dynamic',
        lambda a: funcol.all_reduce(a, 'sum', dist.group.WORLD),
        inputs((8, 3)),
        dtypes=F32,
        # A dynamic batch
        shapes=({0: Dim('b', min=2)},),
    ),
    Case(
        'all_reduce_coalesced',
        lambda a, b: funcol.all_reduce_coalesced([a, b], 'avg', dist.group.WORLD),
        inputs((8, 3), (5,)),
        dtypes=(torch.float16,),
    ),
    Case(
        'all_reduce_bitwise',
        lambda a: [funcol.all_reduce(a, k, dist.group.WORLD) for k in ('band', 'bor', 'bxor')],
        ints(8, 3),
        dtypes=I64_ONLY,
    ),
    Case(
        'reduce_scatter_sum',
        lambda a: funcol.reduce_scatter_tensor(a, 'sum', 0, dist.group.WORLD),
        inputs((8, 3)),
        dtypes=F32,
    ),
    Case(
        'reduce_scatter_coalesced',
        lambda a, b: funcol.reduce_scatter_tensor_coalesced(
            [a, b], 'min', [0, 0], dist.group.WORLD
        ),
        inputs((8, 3), (4,)),
        dtypes=F32,
    ),
    Case(
        'reduce_scatter_autograd',
        lambda a: torch.ops._c10d_functional_autograd.reduce_scatter_tensor(
            a, 'sum', dist.get_world_size(), dist.group.WORLD.group_name
        ),
        inputs((8, 3)),
        dtypes=F32,
    ),
]
MOVE = [
    Case(
        'all_gather_0d',
        lambda a: funcol.all_gather_tensor(a, 0, dist.group.WORLD),
        lambda d: (randn(1).reshape(()).to(d),),
        dtypes=F32,
    ),
    Case(
        'all_gather_coalesced',
        lambda a, b: funcol.all_gather_into_tensor_coalesced([a, b], dist.group.WORLD),
        inputs((2, 3), (5,)),
        dtypes=F32,
    ),
    Case(
        'all_gather_autograd',
        lambda a: torch.ops._c10d_functional_autograd.all_gather_into_tensor(
            a, dist.get_world_size(), dist.group.WORLD.group_name
        ),
        inputs((2, 3)),
        dtypes=F32,
    ),
    Case(
        'all_to_all_autograd',
        lambda a: torch.ops._c10d_functional_autograd.all_to_all_single(
            a, [2] * dist.get_world_size(), [2] * dist.get_world_size(), dist.group.WORLD.group_name
        ),
        inputs((8, 3)),
        dtypes=F32,
    ),
    Case(
        'shard_dim_alltoall',
        lambda a: torch.ops._dtensor.shard_dim_alltoall(a, 0, -1, dist.group.WORLD.group_name),
        inputs((2, 8)),
        dtypes=F32,
    ),
    Case(
        'broadcast',
        lambda a: funcol.broadcast(a, 2, dist.group.WORLD),
        inputs((8, 3)),
        dtypes=F32,
    ),
]


@pytest.mark.parametrize(
    'case,dtype',
    [
        pytest.param(c, d, id=f'{c}-{str(d)[6:]}', marks=c.marks)
        for c in (*REDUCE, *MOVE)
        for d in c.dtypes
    ],
)
def test_collective(world, case, dtype):
    shapes = None if case.shapes is None else (case.shapes,)
    run_on_device(Fn(case.fn).eval(), case.inputs(dtype), shapes, dist.get_world_size())
