"""Decomposition to Core ATen that preserves every op with a lowering."""

import contextlib
import functools

import torch
from torch._export.utils import _check_valid_to_preserve, _is_preservable_cia_op
from torch._higher_order_ops.out_dtype import out_dtype_dense
from torch._library.custom_ops import _maybe_get_opdef
from torch._library.utils import lookup_op
from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode

from . import lower
from .assume import assume
from .builder import opmath
from .lower import custom_ops, optim, quantized

# Ops outside the default table that PyTorch decomposes in `torch._decomp`
TORCH_DECOMP_OPS = (
    torch.ops.aten._addmm_activation.default,
    torch.ops.aten.addmm.dtype,
    torch.ops.aten._batch_norm_no_update.default,
    torch.ops.aten._fused_dropout.default,
    torch.ops.aten.batch_norm_backward.default,
    torch.ops.aten.native_batch_norm.default,
    torch.ops.aten.rrelu_with_noise_backward.default,
    torch.ops.aten.upsample_bicubic2d.default,
    torch.ops.aten.upsample_bilinear2d.default,
    torch.ops.aten.upsample_trilinear3d.default,
    torch.ops.aten.view_copy.dtype,
)


def weight_norm_backward(gy, v, g, norms, dim):
    """ATen's `_weight_norm_differentiable_backward` in the opmath type, rounded once."""
    wide = [t.to(opmath(v.dtype)) for t in (gy, v, g, norms)]
    grads = torch.ops.aten._weight_norm_differentiable_backward.default(*wide, dim)
    return tuple(t.to(v.dtype) for t in grads)


def slow_conv2d_backward(gy, x, w, kernel, stride, padding, mask):
    """`convolution_backward` with one group and no dilation."""
    args = ([w.shape[0]], stride, padding, [1, 1], False, [0, 0], 1, mask)
    return torch.ops.aten.convolution_backward.default(gy, x, w, *args)


def affine_grid_generator(theta, size, align_corners):
    """PyTorch's decomposition, each spatial size of 1 computed at 3 and narrowed to the middle.

    For a size of 1, PyTorch's decomposition builds its one point, at 0, with `torch.tensor`, which
    `torch.export` does not trace as functional.
    """
    wide = [*size[:2], *(3 if n == 1 else n for n in size[2:])]
    op = torch.ops.aten.affine_grid_generator.default
    grid = torch._decomp.decomposition_table[op](theta, wide, align_corners)
    for dim, n in enumerate(size[2:], 1):
        grid = grid.narrow(dim, 1, 1) if n == 1 else grid
    return grid


def base_grid(like, h, w):
    """cuDNN's homogeneous grid of `h` by `w` points from -1 to 1, row-major, a size of 1 at -1."""
    steps = [torch.linspace(-1, 1, n, dtype=like.dtype, device=like.device) for n in (h, w)]
    y, x = torch.meshgrid(*steps, indexing='ij')
    return torch.stack([x, y, torch.ones_like(x)], -1).reshape(1, h * w, 3)


def cudnn_affine_grid(theta, n, c, h, w):
    """cuDNN's affine grid: the base grid transformed by each `theta`."""
    base = base_grid(theta, h, w).expand(n, -1, -1)
    return (base @ theta.transpose(1, 2)).reshape(n, h, w, 2)


def cudnn_affine_grid_backward(gy, n, c, h, w):
    """The gradient of `cudnn_affine_grid` with respect to `theta`."""
    base = base_grid(gy, h, w).expand(n, -1, -1)
    return gy.reshape(n, h * w, 2).transpose(1, 2) @ base


# Extra entries: each op mapped to the ATen op, composite, or kernel that defines it
EXTRA_DECOMPOSITIONS = {
    torch.ops.aten._efficientzerotensor.default: torch.ops.aten.zeros.default,
    torch.ops.aten._scaled_dot_product_attention_math_for_mps.default: (
        torch.ops.aten._scaled_dot_product_attention_math.default
    ),
    torch.ops.aten._slow_conv2d_backward.output_mask: slow_conv2d_backward,
    torch.ops.aten._weight_norm_interface_backward.default: weight_norm_backward,
    torch.ops.aten.affine_grid_generator.default: affine_grid_generator,
    torch.ops.aten.cudnn_affine_grid_generator.default: cudnn_affine_grid,
    torch.ops.aten.cudnn_affine_grid_generator_backward.default: cudnn_affine_grid_backward,
}


def python_composite(op):
    """Whether `op` has a Python CompositeExplicitAutograd kernel that `torch.library` registered
    outside a `custom_op`, a kernel that PyTorch never traces into."""
    schema = op._schema
    name = schema.name.split('::')[-1] + (
        f'.{schema.overload_name}' if schema.overload_name else ''
    )
    key = f'{op.namespace}/{name}/CompositeExplicitAutograd'
    return key in torch.library._impls and _maybe_get_opdef(op) is None


def non_aten_ops(ep):
    """The non-ATen ops in any graph of `ep`."""
    graphs = [m.graph for m in ep.graph_module.modules() if isinstance(m, torch.fx.GraphModule)]
    ops = {n.target for g in graphs for n in g.nodes if isinstance(n.target, torch._ops.OpOverload)}
    return {op for op in ops if op.namespace not in ('aten', 'prims')}


def has_cia_kernel(op):
    """Whether `op` has its own CompositeImplicitAutograd (CIA) kernel, in C++ or `py_kernels`."""
    key = torch._C.DispatchKey.CompositeImplicitAutograd
    return torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), key) or key in op.py_kernels


def resolve_decomposition(op, own):
    """The decomposition of non-ATen op `op`, or None.

    It is its registered decomposition, else its Python CompositeExplicitAutograd kernel in `own`,
    else the exporter's custom-op decomposition when `op` has no CIA kernel. A registered or
    custom-op decomposition issues a warning.
    """
    if (fn := torch._decomp.decomposition_table.get(op)) is not None:
        # Its module and qualified name, else its type's, as for a `functools.partial`
        named = fn if hasattr(fn, '__qualname__') else type(fn)
        assume(
            op.name(),
            f'by its registered decomposition {named.__module__}.{named.__qualname__}',
        )
        return fn
    if op in own:
        return own[op]
    if has_cia_kernel(op) or (row := custom_ops.decomposition(op)) is None:
        return None
    assume(op.name(), f'by the custom-op decomposition {row.form}, as of {row.release}')
    return row.fn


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


@contextlib.contextmanager
def custom_op_decompositions(ep):
    """Yield decomposition-table entries for the non-ATen ops in `ep` that have no lowering.

    A functional op that PyTorch can preserve gets a table entry. Within the context, the
    decomposition of every other op is installed as its CIA kernel.
    """
    # Each op with a Python CompositeExplicitAutograd kernel is decomposed by that kernel.
    key = torch._C.DispatchKey.CompositeExplicitAutograd
    own = {op: functools.partial(op._op_dk, key) for op in non_aten_ops(ep) if python_composite(op)}
    with contextlib.ExitStack() as stack:
        for op in sorted(non_aten_ops(ep), key=lambda op: op.name()):
            if (
                op in lower.LOWER
                or op in quantized.DECOMPOSITIONS
                or (fn := resolve_decomposition(op, own)) is None
            ):
                continue
            # A functional op that PyTorch can preserve gets a table entry.
            if not op._schema.is_mutable and (
                not has_cia_kernel(op) or _check_valid_to_preserve(op)
            ):
                own[op] = fn
                continue
            # Any other op is decomposed through an overridden CIA kernel.
            own.pop(op, None)
            stack.enter_context(override_cia_kernel(op, fn))
        yield own


def table(own=None):
    """The decomposition table, without the ops that have a lowering.

    It merges PyTorch's default table, `EXTRA_DECOMPOSITIONS`, `TORCH_DECOMP_OPS`, `_stack`, the
    functional `_foreach_*` ops, `out_dtype`, the program's `own` entries,
    `quantized.DECOMPOSITIONS`, and `optim.DECOMPOSITIONS`.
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
    table.update(own or {})
    table.update(quantized.DECOMPOSITIONS)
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

    It runs `run_decompositions` with `table`, the `custom_op_decompositions` of the non-ATen ops,
    and `optim.INPLACE` for in-place optimizer ops, then `custom_ops.rewrite_targets`.
    """
    lower.resolve_lazy_lowerings()
    with custom_op_decompositions(ep) as own, contextlib.ExitStack() as stack:
        entries = table(own)
        for op in filter(shadowed_by_backend_kernel, entries):
            stack.enter_context(override_proxy_mode(op, entries[op]))
        for op, fn in optim.INPLACE.items():
            stack.enter_context(override_cia_kernel(op, fn))
        return custom_ops.rewrite_targets(ep.run_decompositions(entries))
