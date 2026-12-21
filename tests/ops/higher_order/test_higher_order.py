"""Higher-order ops that `hop_db` lacks or covers only in inlined form, a branch that returns an
int, subgraphs with random ops, and a map over rows of dynamic width."""

import torch
from torch._higher_order_ops.associative_scan import associative_scan
from torch._higher_order_ops.foreach_map import foreach_map
from torch._higher_order_ops.hints_wrap import hints_wrapper
from torch._higher_order_ops.map import map as map_rows
from torch._higher_order_ops.out_dtype import out_dtype
from torch._higher_order_ops.scan import scan
from torch._higher_order_ops.while_loop import while_loop

from tests.harness import F32, Case, cases, inputs, randint, xfail


@torch.compiler.nested_compile_region
def region(a):
    return a.sin() * 2


@torch.compiler.nested_compile_region
def noisy(a):
    return a + torch.rand_like(a)


CASES = [
    Case(
        'associative_scan',
        lambda a: associative_scan(lambda x, y: x * y, a, dim=1, reverse=True),
        inputs((4, 3)),
        F32,
    ),
    Case(
        'hints_wrapper',
        lambda a: hints_wrapper(torch.sin, (a,), {}, hints={'k': 1}),
        inputs((4, 3)),
        F32,
    ),
    Case(
        'out_dtype_mm',
        lambda a, b: out_dtype(torch.ops.aten.mm.default, torch.int32, a, b),
        lambda d: (randint(-5, 5, 4, 3, dtype=torch.int8), randint(-5, 5, 3, 2, dtype=torch.int8)),
        F32,
    ),
    # Only strict export, by Dynamo, preserves these.
    Case(
        'foreach_map',
        lambda a, b: foreach_map(torch.add, [a, b], [b, a]),
        inputs((4, 3), (4, 3)),
        F32,
        strict=True,
    ),
    Case('invoke_subgraph', lambda a: region(a) + region(a + 1), inputs((4, 3)), F32, strict=True),
    # A branch that returns an int along with a tensor
    Case(
        'cond_int',
        lambda a: torch.cond(a.sum() > 0, lambda a: (a + 1, 3), lambda a: (a - 1, 3), (a,))[0],
        inputs((4, 3)),
        F32,
    ),
]

# Subgraphs with random ops, and a map over rows of dynamic width
RANDOM = [
    Case(
        'cond',
        lambda a: torch.cond(a.sum() > 0, lambda a: a + torch.rand_like(a), lambda a: a - 1, (a,)),
        inputs((4, 3)),
        F32,
    ),
    Case('invoke_subgraph', lambda a: noisy(a) + noisy(a + 1), inputs((4, 3)), F32, strict=True),
    Case(
        'while_loop',
        lambda a: while_loop(
            lambda i, a: i < 3, lambda i, a: (i + 1, a + torch.rand_like(a)), (torch.tensor(0), a)
        )[1],
        inputs((4, 3)),
        F32,
    ),
    Case(
        'while_loop_cond',
        lambda a: while_loop(
            lambda i, a: torch.rand(()) < 0.5, lambda i, a: (i + 1, a * 2), (torch.tensor(0), a)
        )[1],
        inputs((4, 3)),
        F32,
        xfail(NotImplementedError, 'a stablehlo.while condition cannot return the RNG state'),
    ),
    Case(
        'while_loop_stack_output',
        lambda a: torch.ops.higher_order.while_loop_stack_output(
            lambda i, a: i < 3,
            lambda i, a: (i + 1, a + torch.rand_like(a)),
            (torch.tensor(0), a),
            (),
        ),
        inputs((4, 3)),
        F32,
        xfail(NotImplementedError, 'bounded_dynamism: no bound for a step count'),
    ),
    Case(
        'scan',
        lambda c, xs: scan(lambda c, x: (c + x, c * torch.rand_like(x)), c, xs),
        inputs((3,), (5, 3)),
        F32,
    ),
    Case(
        'map_width',
        lambda xs: map_rows(lambda x: x * 2, xs),
        inputs((5, 4)),
        F32,
        xfail(NotImplementedError, 'bounded_dynamism: no bound for a `dynamic_gather` row'),
        shapes=({1: torch.export.Dim('s', min=2)},),
    ),
]


test_higher_order = cases(CASES)
test_higher_order_random = cases(RANDOM)
