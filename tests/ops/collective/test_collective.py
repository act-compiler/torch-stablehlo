"""Functional collectives over all ranks, with each rank as one XLA CPU replica."""

import pytest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch.export import Dim

from tests.harness import F32, I64_ONLY, Case, Fn, inputs, ints, run_on_device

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


@pytest.mark.parametrize(
    'case,dtype',
    [pytest.param(c, d, id=f'{c}-{str(d)[6:]}', marks=c.marks) for c in REDUCE for d in c.dtypes],
)
def test_collective(world, case, dtype):
    shapes = None if case.shapes is None else (case.shapes,)
    run_on_device(Fn(case.fn).eval(), case.inputs(dtype), shapes, dist.get_world_size())
