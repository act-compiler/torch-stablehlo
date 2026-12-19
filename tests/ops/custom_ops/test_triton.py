"""Triton kernels: a `triton_op` is exported through its registered decomposition, and export raises
for a kernel launched outside a `triton_op`."""

from importlib.util import find_spec

import pytest
import torch

from tests.harness import Fn, inputs, run_on_device


def launched(x, y):
    from torch.library import wrap_triton

    from tests.ops.custom_ops.triton_add import add

    out = torch.empty_like(x)
    wrap_triton(add)[(1,)](x, y, out, x.numel(), BLOCK=16)
    return out


# A `triton_op` with a registered decomposition
@torch.library.triton_op('custom_ops::triton_add', mutates_args=())
def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return launched(x, y)


@torch._decomp.register_decomposition(torch.ops.custom_ops.triton_add.default)
def triton_add_decomposition(x, y):
    return x + y


# Export runs each `triton_op` on fake tensors, which requires Triton.
TRITON = pytest.mark.skipif(find_spec('triton') is None, reason='Triton is not installed')


@TRITON
def test_registered_triton_op():
    match = f'custom_ops::triton_add: by its registered decomposition {__name__}.triton_add_decomposition'
    with pytest.warns(UserWarning, match=match):
        run_on_device(
            Fn(torch.ops.custom_ops.triton_add).eval(), inputs((10,), (10,))(torch.float32)
        )


@TRITON
def test_bare_triton_raises():
    with pytest.raises(NotImplementedError, match=f'Triton kernel {__package__}.triton_add.add '):
        run_on_device(Fn(launched).eval(), inputs((10,), (10,))(torch.float32))
