"""Stubs of SGLang's `sgl_kernel` ops with the upstream schemas are exported through their
custom-op decompositions, with a warning."""

import pytest
import torch

from tests.harness import F32, Case, Fn, inputs, randint, randn, run_on_device
from tests.ops.custom_ops.stub_ops import define

# Stubs of SGLang's ops with their upstream schemas
LIB = torch.library.Library('sgl_kernel', 'FRAGMENT')
for schema in (
    'rmsnorm(Tensor! output, Tensor input, Tensor weight, float eps, bool enable_pdl) -> ()',
    (
        'fused_add_rmsnorm(Tensor! input, Tensor! residual, Tensor weight, float eps, '
        'bool enable_pdl) -> ()'
    ),
    'gemma_rmsnorm(Tensor! output, Tensor input, Tensor weight, float eps, bool enable_pdl) -> ()',
    (
        'gemma_fused_add_rmsnorm(Tensor! input, Tensor! residual, Tensor weight, float eps, '
        'bool enable_pdl) -> ()'
    ),
    'silu_and_mul(Tensor! out, Tensor input) -> ()',
    'gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()',
    'gelu_and_mul(Tensor! out, Tensor input) -> ()',
    (
        'rotary_embedding(Tensor positions, Tensor! query, Tensor!? key, int head_size, '
        'Tensor cos_sin_cache, bool is_neox) -> ()'
    ),
):
    define(LIB, schema)

EPS = 1e-6


def norm(op):
    def fn(x, w):
        out = torch.empty_like(x)
        op(out, x, w, EPS, False)
        return out

    return fn


def fused_add(op):
    def fn(x, r, w):
        x, r = x.clone(), r.clone()
        op(x, r, w, EPS, False)
        return x, r

    return fn


def and_mul(op):
    def fn(x):
        out = x.new_empty(*x.shape[:-1], x.shape[-1] // 2)
        op(out, x)
        return out

    return fn


def rotary_gptj(q, k, cache, positions):
    q, k = q.clone(), k.clone()
    torch.ops.sgl_kernel.rotary_embedding(positions, q, k, 16, cache, False)
    return q, k


OPS = [
    (Case('rmsnorm', norm(torch.ops.sgl_kernel.rmsnorm), inputs((6, 32), (32,)), F32), 'rmsnorm'),
    (
        Case(
            'fused_add_rmsnorm',
            fused_add(torch.ops.sgl_kernel.fused_add_rmsnorm),
            inputs((6, 32), (6, 32), (32,)),
            F32,
        ),
        'fused_add_rmsnorm',
    ),
    (
        Case(
            'gemma_rmsnorm', norm(torch.ops.sgl_kernel.gemma_rmsnorm), inputs((6, 32), (32,)), F32
        ),
        'gemma_rmsnorm',
    ),
    (
        Case(
            'gemma_fused_add_rmsnorm',
            fused_add(torch.ops.sgl_kernel.gemma_fused_add_rmsnorm),
            inputs((6, 32), (6, 32), (32,)),
            (torch.float16,),
        ),
        'gemma_fused_add_rmsnorm',
    ),
    *[
        (
            Case(
                f'{n}_and_mul',
                and_mul(getattr(torch.ops.sgl_kernel, f'{n}_and_mul')),
                inputs((6, 64)),
                F32,
            ),
            f'{n}_and_mul',
        )
        for n in ('silu', 'gelu', 'gelu_tanh')
    ],
    (
        Case(
            'rotary_gptj',
            rotary_gptj,
            # Query, key, an f32 cache of 32 positions by 16 dims, and 6 positions
            lambda d: (*inputs((6, 64), (6, 2, 16))(d), randn(32, 16), randint(0, 32, 6)),
            F32,
        ),
        'rotary_embedding',
    ),
]


@pytest.mark.parametrize(
    'case,dtype,op',
    [
        pytest.param(c, d, op, id=f'{c}-{str(d)[6:]}', marks=c.marks)
        for c, op in OPS
        for d in c.dtypes
    ],
)
def test_sglang(case, dtype, op):
    with pytest.warns(UserWarning, match=f'sgl_kernel::{op}: by the custom-op decomposition'):
        run_on_device(Fn(case.fn).eval(), case.inputs(dtype))


def test_rmsnorm_weight_per_token():
    with pytest.raises(
        NotImplementedError, match='sgl_kernel::rmsnorm with a 2-D weight is not supported'
    ):
        run_on_device(
            Fn(norm(torch.ops.sgl_kernel.rmsnorm)).eval(), inputs((6, 32), (6, 32))(torch.float32)
        )
