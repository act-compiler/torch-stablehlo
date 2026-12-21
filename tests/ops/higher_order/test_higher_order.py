"""Higher-order ops that `hop_db` lacks or covers only in inlined form, a branch that returns an
int, and subgraphs with random ops."""

import torch
from torch._higher_order_ops.foreach_map import foreach_map
from torch._higher_order_ops.hints_wrap import hints_wrapper
from torch._higher_order_ops.out_dtype import out_dtype

from tests.harness import F32, Case, cases, inputs, randint


@torch.compiler.nested_compile_region
def region(a):
    return a.sin() * 2


@torch.compiler.nested_compile_region
def noisy(a):
    return a + torch.rand_like(a)


CASES = [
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

# Subgraphs with random ops
RANDOM = [
    Case(
        'cond',
        lambda a: torch.cond(a.sum() > 0, lambda a: a + torch.rand_like(a), lambda a: a - 1, (a,)),
        inputs((4, 3)),
        F32,
    ),
    Case('invoke_subgraph', lambda a: noisy(a) + noisy(a + 1), inputs((4, 3)), F32, strict=True),
]


test_higher_order = cases(CASES)
test_higher_order_random = cases(RANDOM)
