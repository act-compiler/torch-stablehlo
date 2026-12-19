"""Collectives that differ by rank, process groups that are not initialized during export, and
programs that torch.export rejects."""

import pytest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

from tests.harness import F32, Case, Fn, inputs, randn, run_on_device, xfail
from torch_stablehlo import export

UNSUPPORTED = [
    Case(
        'isend_unused',
        lambda a: (
            torch.ops._c10d_functional.isend(a, 1, 0, dist.group.WORLD.group_name),
            a + 1,
        )[1],
        inputs((8, 3)),
        dtypes=F32,
        marks=xfail(NotImplementedError, 'a side effect that feeds no output'),
    ),
    Case(
        'all_reduce_premul_sum',
        lambda a: torch.ops._c10d_functional.all_reduce(
            a, 'premul_sum', dist.group.WORLD.group_name
        ),
        inputs((8, 3)),
        dtypes=F32,
        marks=xfail(
            NotImplementedError, 'premul_sum: the functional collective receives no scale factor'
        ),
    ),
    Case(
        'all_reduce_unknown_op',
        lambda a: torch.ops._c10d_functional.all_reduce(a, 'mean', dist.group.WORLD.group_name),
        inputs((8, 3)),
        dtypes=F32,
        marks=xfail(NotImplementedError, 'no c10d reduce op of that name'),
    ),
    Case(
        'all_reduce_unknown_group',
        lambda a: torch.ops._c10d_functional.all_reduce(a, 'sum', 'unknown'),
        inputs((8, 3)),
        dtypes=F32,
        marks=xfail(NotImplementedError, 'no initialized process group has that name'),
    ),
    Case(
        'all_reduce_',
        lambda a: torch.ops._c10d_functional.all_reduce_(
            a.clone(), 'sum', dist.group.WORLD.group_name
        ),
        inputs((8, 3)),
        dtypes=F32,
        marks=xfail(RuntimeError, 'torch.export rejects a custom op whose output aliases an input'),
    ),
]


@pytest.mark.parametrize(
    'case,dtype',
    [
        pytest.param(c, d, id=f'{c}-{str(d)[6:]}', marks=c.marks)
        for c in UNSUPPORTED
        for d in c.dtypes
    ],
)
def test_unsupported(world, case, dtype):
    run_on_device(Fn(case.fn).eval(), case.inputs(dtype), None, dist.get_world_size())


@xfail(NotImplementedError, 'a subgroup: each rank knows only its own')
def test_subgroup(world):
    half = dist.new_group([0, 1])
    run_on_device(
        Fn(lambda a: funcol.all_reduce(a, 'sum', half)).eval(),
        (randn(8, 3),),
        None,
        dist.get_world_size(),
    )


@xfail(
    NotImplementedError,
    'replica_groups come from the process group that is initialized during export',
)
def test_group_destroyed(world):
    ep = torch.export.export(Fn(lambda a: funcol.all_reduce(a, 'sum', world)), (randn(8, 3),))
    dist.destroy_process_group()
    export(ep)
