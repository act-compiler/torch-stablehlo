"""Stubs of Hugging Face Hub kernel ops, each under a build's namespace, are exported through their
custom-op decompositions, with a warning."""

import pytest
import torch

from tests.harness import F32, Case, Fn, inputs, run_on_device
from tests.ops.custom_ops.stub_ops import define

# Stubs of Hub kernel builds with their upstream schemas
ROTARY = torch.library.Library('_rotary_cuda_0000000', 'FRAGMENT')
define(
    ROTARY,
    'apply_rotary(Tensor x1, Tensor x2, Tensor cos, Tensor sin, Tensor! out1, Tensor! out2, '
    'bool conj) -> ()',
)
ACTIVATION = torch.library.Library('_activation_0123abc_dirty', 'FRAGMENT')
ACTIVATIONS = ('silu', 'gelu', 'gelu_tanh', 'gelu_new', 'gelu_fast', 'gelu_quick')
for name in ('silu_and_mul', 'gelu_and_mul', 'gelu_tanh_and_mul', *ACTIVATIONS):
    define(ACTIVATION, f'{name}(Tensor! out, Tensor input) -> ()')


def rotated_conj(x1, x2, cos, sin):
    out1, out2 = torch.empty_like(x1), torch.empty_like(x2)
    torch.ops._rotary_cuda_0000000.apply_rotary(x1, x2, cos, sin, out1, out2, True)
    return out1, out2


def in_place(q, cos, sin):
    """`q`'s halves rotated in place, as transformers calls the kernel."""
    q = q.clone()
    q1, q2 = q[..., :8], q[..., 8:]
    torch.ops._rotary_cuda_0000000.apply_rotary(q1, q2, cos, sin, q1, q2, False)
    return q


def and_mul(name):
    def fn(x):
        out = x.new_empty(*x.shape[:-1], x.shape[-1] // 2)
        getattr(torch.ops._activation_0123abc_dirty, name)(out, x)
        return out

    return fn


def applied(name):
    def fn(x):
        out = torch.empty_like(x)
        getattr(torch.ops._activation_0123abc_dirty, name)(out, x)
        return out

    return fn


CASES = [
    (
        Case(
            'apply_rotary_conj',
            rotated_conj,
            # Halves of (batch, heads, sequence, dim), then cos and sin per position
            inputs((2, 4, 6, 8), (2, 4, 6, 8), (1, 1, 6, 8), (1, 1, 6, 8)),
            F32,
        ),
        'apply_rotary',
    ),
    (
        Case(
            'apply_rotary_in_place',
            in_place,
            inputs((2, 4, 6, 16), (1, 1, 6, 8), (1, 1, 6, 8)),
            F32,
        ),
        'apply_rotary',
    ),
    *[
        (Case(n, and_mul(n), inputs((6, 64)), F32), n)
        for n in ('silu_and_mul', 'gelu_and_mul', 'gelu_tanh_and_mul')
    ],
    *[(Case(n, applied(n), inputs((6, 32)), F32), n) for n in ACTIVATIONS],
]


@pytest.mark.parametrize(
    'case,dtype,op',
    [
        pytest.param(c, d, op, id=f'{c}-{str(d)[6:]}', marks=c.marks)
        for c, op in CASES
        for d in c.dtypes
    ],
)
def test_hub(case, dtype, op):
    with pytest.warns(UserWarning, match=f'::{op}: by the custom-op decomposition'):
        run_on_device(Fn(case.fn).eval(), case.inputs(dtype))
