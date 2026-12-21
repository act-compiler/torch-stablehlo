"""Decomposition to Core ATen that preserves every op with a lowering."""

import contextlib
import functools

import torch
from torch._export.utils import _is_preservable_cia_op
from torch._higher_order_ops.out_dtype import out_dtype_dense
from torch._library.utils import lookup_op
from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode

from . import lower
from .builder import opmath
from .lower import optim

# Ops outside the default table that PyTorch decomposes in `torch._decomp`
TORCH_DECOMP_OPS = (
    torch.ops.aten._addmm_activation.default,
    torch.ops.aten.addmm.dtype,
    torch.ops.aten._batch_norm_no_update.default,
    torch.ops.aten._fused_dropout.default,
    torch.ops.aten.batch_norm_backward.default,
    torch.ops.aten.native_batch_norm.default,
    torch.ops.aten.rrelu_with_noise_backward.default,
    torch.ops.aten.view_copy.dtype,
)


def weight_norm_backward(gy, v, g, norms, dim):
    """ATen's `_weight_norm_differentiable_backward` in the opmath type, rounded once."""
    wide = [t.to(opmath(v.dtype)) for t in (gy, v, g, norms)]
    grads = torch.ops.aten._weight_norm_differentiable_backward.default(*wide, dim)
    return tuple(t.to(v.dtype) for t in grads)


# Extra entries: each op mapped to the ATen op, composite, or kernel that defines it
EXTRA_DECOMPOSITIONS = {
    torch.ops.aten._efficientzerotensor.default: torch.ops.aten.zeros.default,
    torch.ops.aten._scaled_dot_product_attention_math_for_mps.default: (
        torch.ops.aten._scaled_dot_product_attention_math.default
    ),
    torch.ops.aten._weight_norm_interface_backward.default: weight_norm_backward,
}


@contextlib.contextmanager
def override_cia_kernel(op, fn):
    """Within the context, `fn` replaces the CIA kernel of `op`."""
    key = torch._C.DispatchKey.CompositeImplicitAutograd
    saved = op.py_kernels.copy()
    op.py_kernels.pop(key, None)
    op.py_impl(key)(fn)
    try:
        yield
    finally:
        op.py_kernels.clear()
        op.py_kernels.update(saved)
        op._dispatch_cache.clear()


def table():
    """The decomposition table, without the ops that have a lowering.

    It merges PyTorch's default table, `EXTRA_DECOMPOSITIONS`, `TORCH_DECOMP_OPS`, `_stack`, the
    functional `_foreach_*` ops, `out_dtype`, and `optim.DECOMPOSITIONS`.
    """
    table = torch.export.default_decompositions()
    table.update(EXTRA_DECOMPOSITIONS)
    for op in TORCH_DECOMP_OPS:
        table[op] = torch._decomp.decomposition_table[op]
    # `_stack` by `torch._refs.stack`
    table[torch.ops.aten._stack.default] = torch._refs.stack
    table[torch.ops.higher_order.out_dtype] = out_dtype_dense
    # Each functional `_foreach_*` op by its ATen CompositeExplicitAutograd kernel
    key = torch._C.DispatchKey.CompositeExplicitAutograd
    names = torch._C._dispatch_get_registrations_for_dispatch_key(key.name)
    ops = [lookup_op(name) for name in names if name.startswith('aten::_foreach_')]
    table.update({op: functools.partial(op._op_dk, key) for op in ops if not op._schema.is_mutable})
    # The CompositeExplicitAutograd kernel of `_foreach_zero` writes in place.
    table[torch.ops.aten._foreach_zero.default] = lambda ts: [torch.zeros_like(t) for t in ts]
    table.update(optim.DECOMPOSITIONS)
    for op in [op for op in table if op in lower.LOWER]:
        del table[op]
    return table


def shadowed_by_backend_kernel(op):
    """Whether `run_decompositions` would leave the table entry of `op` unused.

    It installs the entry as the CIA kernel of `op`, which a CPU or CUDA kernel outranks.
    """
    keys = torch._C.DispatchKey.CPU, torch._C.DispatchKey.CUDA
    return _is_preservable_cia_op(op) and any(
        torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), key) for key in keys
    )


@contextlib.contextmanager
def override_proxy_mode(op, fn):
    """Within the context, tracing runs `fn` instead of recording `op`, as for a table entry."""

    def run(mode, *args, **kwargs):
        with mode:
            return fn(*args, **kwargs)

    op.py_impl(ProxyTorchDispatchMode)(run)
    try:
        yield
    finally:
        del op.python_key_table[ProxyTorchDispatchMode]
        op._dispatch_cache.clear()


def decompose(ep):
    """`ep` decomposed to Core ATen, preserving each op that has a lowering.

    It runs `run_decompositions` with `table`, and `optim.INPLACE` for in-place optimizer ops.
    """
    with contextlib.ExitStack() as stack:
        entries = table()
        for op in filter(shadowed_by_backend_kernel, entries):
            stack.enter_context(override_proxy_mode(op, entries[op]))
        for op, fn in optim.INPLACE.items():
            stack.enter_context(override_cia_kernel(op, fn))
        return ep.run_decompositions(entries)
