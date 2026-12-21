"""A stub of transformers' custom op is exported through its target rewrite, with a warning."""

import pytest
import torch

from tests.harness import F32, Case, Fn, randn, run_on_device
from torch_stablehlo import export


# A stub of transformers' custom op with the upstream signature, for CUDA only
@torch.library.custom_op('transformers::grouped_mm_fallback', mutates_args=(), device_types='cuda')
def grouped_mm_fallback(
    input: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    raise NotImplementedError('This stub op cannot run: only its fake kernel is implemented.')


@grouped_mm_fallback.register_fake
def grouped_mm_fallback_fake(input, weight, offs):
    return input.new_empty(input.shape[0], weight.shape[2])


CASES = [
    Case(
        'grouped_mm_fallback_i64',
        torch.ops.transformers.grouped_mm_fallback,
        # 13 rows, one weight per group, and the int64 ends of groups of 3, 4, 0, and 6 rows
        lambda d: (
            randn(13, 16).to(d),
            randn(4, 16, 8).to(d),
            torch.tensor([3, 7, 7, 13], dtype=torch.int64),
        ),
        F32,
    ),
]


@pytest.mark.parametrize(
    'case,dtype',
    [pytest.param(c, d, id=f'{c}-{str(d)[6:]}', marks=c.marks) for c in CASES for d in c.dtypes],
)
def test_transformers(case, dtype):
    args = case.inputs(dtype)
    run_on_device(Fn(case.fn).eval(), args)
    ep = torch.export.export(Fn(case.fn).eval(), args)
    with pytest.warns(
        UserWarning, match='transformers::grouped_mm_fallback: by the target rewrite'
    ):
        text = export(ep).text
    assert 'chlo.ragged_dot' in text
