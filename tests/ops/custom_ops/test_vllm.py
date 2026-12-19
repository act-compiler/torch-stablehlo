"""Stubs of vLLM's `_C` ops with the upstream schemas are exported through their custom-op
decompositions, with a warning."""

import pytest
import torch

from tests.harness import F32, Case, Fn, inputs, randint, randn, run_on_device
from tests.ops.custom_ops.stub_ops import define

# Stubs of vLLM's ops with their upstream schemas
LIB = torch.library.Library('_C', 'FRAGMENT')
for schema in (
    'rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()',
    'fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, float epsilon) -> ()',
    'silu_and_mul(Tensor! result, Tensor input) -> ()',
    'gelu_and_mul(Tensor! out, Tensor input) -> ()',
    'gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()',
    (
        'rotary_embedding(Tensor positions, Tensor! query, Tensor!? key, int head_size, '
        'Tensor cos_sin_cache, bool is_neox, int rope_dim_offset=0, bool inverse=False) -> ()'
    ),
):
    define(LIB, schema)

EPS = 1e-6


def rms_norm_no_weight(x):
    out = torch.empty_like(x)
    torch.ops._C.rms_norm(out, x, None, EPS)
    return out


def fused_add_rms_norm(x, r, w):
    x, r = x.clone(), r.clone()
    torch.ops._C.fused_add_rms_norm(x, r, w, EPS)
    return x, r


def and_mul(op):
    def fn(x):
        out = x.new_empty(*x.shape[:-1], x.shape[-1] // 2)
        op(out, x)
        return out

    return fn


def rotary(q, k, cache, positions, **kw):
    """`q` and `k` after `rotary_embedding` with head size 16, or `q` alone for a None `k`."""
    q, k = q.clone(), None if k is None else k.clone()
    torch.ops._C.rotary_embedding(positions, q, k, 16, cache, **kw)
    return q if k is None else (q, k)


def rope(q, k, rot, *positions):
    """Inputs: the query and key in the given dtype (the query alone for a None `k`), an f32 cache
    of 32 positions by `rot` dims, and positions of shape `positions`."""
    shapes = [q] if k is None else [q, k]
    return lambda d: (*inputs(*shapes)(d), randn(32, rot), randint(0, 32, *positions))


CASES = [
    (Case('rms_norm_no_weight', rms_norm_no_weight, inputs((6, 32)), F32), '_C::rms_norm: '),
    (
        Case('fused_add_rms_norm', fused_add_rms_norm, inputs((6, 32), (6, 32), (32,)), F32),
        '_C::fused_add_rms_norm: ',
    ),
    *[
        (Case(n, and_mul(getattr(torch.ops._C, n)), inputs((6, 64)), F32), f'_C::{n}: ')
        for n in ('silu_and_mul', 'gelu_and_mul', 'gelu_tanh_and_mul')
    ],
    # Half of each head, from element 4 on, rotated inversely, with positions of shape (2, 3)
    (
        Case(
            'rotary_gptj_offset_inverse',
            lambda q, k, c, p: rotary(q, k, c, p, is_neox=False, rope_dim_offset=4, inverse=True),
            rope((2, 3, 4, 16), (2, 3, 2, 16), 8, 2, 3),
            F32,
        ),
        '_C::rotary_embedding: ',
    ),
    (
        Case(
            'rotary_no_key',
            lambda q, c, p: rotary(q, None, c, p, is_neox=True),
            rope((6, 4, 16), None, 16, 6),
            F32,
        ),
        '_C::rotary_embedding: ',
    ),
]


@pytest.mark.parametrize(
    'case,dtype,match',
    [
        pytest.param(c, d, m, id=f'{c}-{str(d)[6:]}', marks=c.marks)
        for c, m in CASES
        for d in c.dtypes
    ],
)
def test_vllm(case, dtype, match):
    with pytest.warns(UserWarning, match=match):
        run_on_device(Fn(case.fn).eval(), case.inputs(dtype))
