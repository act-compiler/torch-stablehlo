"""How a custom op is exported: a registered decomposition takes precedence over a Python
CompositeExplicitAutograd kernel and a custom-op decomposition. Export raises for an op with none
of them, and for an op whose schema differs from its custom-op decomposition's."""

import functools
import re

import pytest
import torch

from tests.harness import Fn, inputs, run_on_device
from tests.ops.custom_ops.stub_ops import define
from torch_stablehlo import export

X, Y = inputs((4, 6), (6, 8))(torch.float32)


# A functional op and a mutating op, each with a registered decomposition
@torch.library.custom_op('custom_ops::mm', mutates_args=(), device_types='cuda')
def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError('This stub op cannot run: only its fake kernel is implemented.')


@mm.register_fake
def mm_fake(a, b):
    return a.new_empty(a.shape[0], b.shape[1])


@torch._decomp.register_decomposition(torch.ops.custom_ops.mm.default)
def mm_decomposition(a, b):
    return torch.mm(a, b)


LIB = torch.library.Library('custom_ops', 'FRAGMENT')
define(LIB, 'mm_into(Tensor! out, Tensor a, Tensor b) -> ()')


@torch._decomp.register_decomposition(torch.ops.custom_ops.mm_into.default)
def mm_into_decomposition(out, a, b):
    out.copy_(torch.mm(a, b))


def into(a, b):
    out = a.new_empty(a.shape[0], b.shape[1])
    torch.ops.custom_ops.mm_into(out, a, b)
    return out


# A mutating `custom_op` with a registered decomposition
@torch.library.custom_op('custom_ops::mm_out', mutates_args=('out',), device_types='cuda')
def mm_out(out: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
    raise NotImplementedError('This stub op cannot run: only its fake kernel is implemented.')


@mm_out.register_fake
def mm_out_fake(out, a, b):
    return None


@torch._decomp.register_decomposition(torch.ops.custom_ops.mm_out.default)
def mm_out_decomposition(out, a, b):
    out.copy_(torch.mm(a, b))


def out_of(a, b):
    out = a.new_empty(a.shape[0], b.shape[1])
    mm_out(out, a, b)
    return out


# Ops with their own CIA kernel and a registered decomposition
def mm_twice(a, b):
    return torch.mm(a, b) * 2


def mm_twice_into(out, a, b):
    out.copy_(torch.mm(a, b) * 2)


LIB.define('mm_twice(Tensor a, Tensor b) -> Tensor')
LIB.impl('mm_twice', mm_twice, 'CompositeImplicitAutograd')
LIB.define('mm_twice_into(Tensor! out, Tensor a, Tensor b) -> ()')
LIB.impl('mm_twice_into', mm_twice_into, 'CompositeImplicitAutograd')


@torch._decomp.register_decomposition(torch.ops.custom_ops.mm_twice.default)
def mm_twice_decomposition(a, b):
    return torch.mm(a, b)


@torch._decomp.register_decomposition(torch.ops.custom_ops.mm_twice_into.default)
def mm_twice_into_decomposition(out, a, b):
    out.copy_(torch.mm(a, b))


def twice_into(a, b):
    out = a.new_empty(a.shape[0], b.shape[1])
    torch.ops.custom_ops.mm_twice_into(out, a, b)
    return out


# An aliasing op, which PyTorch does not preserve, with its own CIA kernel
LIB.define('turned(Tensor(a) a) -> Tensor(a)')
LIB.impl('turned', lambda a: a.t(), 'CompositeImplicitAutograd')


@torch._decomp.register_decomposition(torch.ops.custom_ops.turned.default)
def turned_decomposition(a):
    return a.view(a.shape)


def turned(a):
    return torch.ops.custom_ops.turned(a) + 1


# A functional op whose registered decomposition is a `functools.partial`
@torch.library.custom_op('custom_ops::scaled', mutates_args=(), device_types='cuda')
def scaled(a: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError('This stub op cannot run: only its fake kernel is implemented.')


@scaled.register_fake
def scaled_fake(a):
    return torch.empty_like(a)


# A partial has no annotations, so set its table entry directly.
torch._decomp.decomposition_table[torch.ops.custom_ops.scaled.default] = functools.partial(
    torch.mul, other=3.0
)


# A mutating op whose only definition is its Python CompositeExplicitAutograd kernel
def mm_own_into(out, a, b):
    out.copy_(torch.mm(a, b))


LIB.define('mm_own_into(Tensor! out, Tensor a, Tensor b) -> ()')
LIB.impl('mm_own_into', mm_own_into, 'CompositeExplicitAutograd')


def own_into(a, b):
    out = a.new_empty(a.shape[0], b.shape[1])
    torch.ops.custom_ops.mm_own_into(out, a, b)
    return out


# A Hub op with both a custom-op and a registered decomposition
HUB = torch.library.Library('_activation_cuda_1111111', 'FRAGMENT')
define(HUB, 'silu_and_mul(Tensor! out, Tensor input) -> ()')


@torch._decomp.register_decomposition(torch.ops._activation_cuda_1111111.silu_and_mul.default)
def silu_and_mul_decomposition(out, x):
    d = x.shape[-1] // 2
    out.copy_(torch.nn.functional.silu(x[..., :d]) * x[..., d:])


def silu_and_mul(x):
    out = x.new_empty(x.shape[0], x.shape[1] // 2)
    torch.ops._activation_cuda_1111111.silu_and_mul(out, x)
    return out


# A Hub op whose schema differs from its custom-op decomposition's
OTHER = torch.library.Library('_activation_2222222', 'FRAGMENT')
define(OTHER, 'silu_and_mul(Tensor! out, Tensor input, float limit) -> ()')


# A functional op and a mutating op with no decomposition and no composite kernel
@torch.library.custom_op('custom_ops::unmapped', mutates_args=(), device_types='cuda')
def unmapped(a: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError('This stub op cannot run: only its fake kernel is implemented.')


@unmapped.register_fake
def unmapped_fake(a):
    return torch.empty_like(a)


define(LIB, 'unmapped_into(Tensor! out, Tensor a) -> ()')


def unmapped_into(a):
    out = torch.empty_like(a)
    torch.ops.custom_ops.unmapped_into(out, a)
    return out


def registered(name):
    return f'custom_ops::{name}: by its registered decomposition {__name__}.{name}_decomposition'


@pytest.mark.parametrize(
    'fn,match',
    [
        # The decomposition table applies before the CUDA kernel.
        pytest.param(torch.ops.custom_ops.mm, registered('mm'), id='functional'),
        pytest.param(into, registered('mm_into'), id='mutating'),
        pytest.param(out_of, registered('mm_out'), id='mutating_custom_op'),
    ],
)
def test_registered(fn, match):
    with pytest.warns(UserWarning, match=match):
        run_on_device(Fn(fn).eval(), (X, Y))


@pytest.mark.parametrize(
    'fn,args,name,absent',
    [
        pytest.param(torch.ops.custom_ops.mm_twice, (X, Y), 'mm_twice', 'multiply', id='implicit'),
        pytest.param(twice_into, (X, Y), 'mm_twice_into', 'multiply', id='implicit_mutating'),
        pytest.param(turned, inputs((4, 4))(torch.float32), 'turned', 'transpose', id='aliasing'),
    ],
)
def test_registered_over_cia_kernel(fn, args, name, absent):
    # No `stablehlo.<absent>`: the op's own CIA kernel did not run.
    ep = torch.export.export(Fn(fn).eval(), args)
    with pytest.warns(UserWarning, match=registered(name)):
        text = export(ep).text
    assert f'stablehlo.{absent}' not in text


def test_registered_partial():
    match = 'custom_ops::scaled: by its registered decomposition functools.partial$'
    with pytest.warns(UserWarning, match=match):
        run_on_device(Fn(torch.ops.custom_ops.scaled).eval(), (X,))


def test_composite_explicit_autograd_mutating(recwarn):
    run_on_device(Fn(own_into).eval(), (X, Y))
    assert not [w for w in recwarn if 'custom_ops::mm_own_into' in str(w.message)]


def test_registered_before_custom_op_decomposition(recwarn):
    run_on_device(Fn(silu_and_mul).eval(), inputs((6, 64))(torch.float32))
    messages = [str(w.message) for w in recwarn if 'silu_and_mul' in str(w.message)]
    name = '_activation_cuda_1111111::silu_and_mul'
    assert messages == [
        f'{name}: by its registered decomposition {__name__}.silu_and_mul_decomposition'
    ]


def test_other_schema_raises():
    def fn(x):
        out = x.new_empty(x.shape[0], x.shape[1] // 2)
        torch.ops._activation_2222222.silu_and_mul(out, x, 7.0)
        return out

    with pytest.raises(NotImplementedError, match='its custom-op decomposition, written for '):
        run_on_device(Fn(fn).eval(), inputs((6, 64))(torch.float32))


@pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason='no registered decomposition and no custom-op decomposition',
)
@pytest.mark.parametrize(
    'fn',
    [
        pytest.param(torch.ops.custom_ops.unmapped, id='functional'),
    ],
)
def test_unmapped(fn):
    run_on_device(Fn(fn).eval(), (X,))


def test_unmapped_hint():
    hint = (
        'custom_ops.unmapped_into.default (register its decomposition with '
        'torch._decomp.register_decomposition, or add a custom-op decomposition under '
        'torch_stablehlo.lower.custom_ops)'
    )
    with pytest.raises(NotImplementedError, match=re.escape(hint)):
        run_on_device(Fn(unmapped_into).eval(), (X,))
