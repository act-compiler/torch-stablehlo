"""Factory lowerings: fills, `resize`, `scalar_tensor`, ranges, `linspace`, and `logspace`."""

import torch
from torch._prims_common import (
    corresponding_complex_dtype,
    is_non_overlapping_and_dense_or_false,
)

from ...builder import DynamicDim, opmath, shlo, static, tensor_type
from ...compare import compare_values
from ...dtypes import F32_ACCUMULATED, I64
from .. import lowers
from ..index.sizes import numel
from ..values import iota, transposed

# Fill ops: their constant, or None to read the value argument
FILLS = {
    torch.ops.aten.full.default: None,
    torch.ops.aten.full_like.default: None,
    torch.ops.aten.fill.Scalar: None,
    torch.ops.aten.zeros.default: 0,
    torch.ops.aten.zeros_like.default: 0,
    torch.ops.aten.empty.memory_format: 0,
    torch.ops.aten.empty_like.default: 0,
    torch.ops.aten.empty_strided.default: 0,
    torch.ops.aten.new_zeros.default: 0,
    torch.ops.aten.new_empty.default: 0,
    torch.ops.aten.new_empty_strided.default: 0,
    torch.ops.aten.empty_permuted.default: 0,
    torch.ops.aten.ones.default: 1,
    torch.ops.aten.ones_like.default: 1,
    torch.ops.aten.new_ones.default: 1,
    torch.ops.aten._new_zeros_with_same_feature_meta.default: 0,
    torch.ops.aten.set.default: 0,
}


@lowers(*FILLS)
def fill(B, node, *args, **kwargs):
    sizes, dtype = B.out(node)
    value = FILLS[node.target]
    # The value argument: a number or a symbolic size
    return B.operand(args[1], sizes, dtype) if value is None else B.const(value, dtype, sizes)


def storage_order(B, val):
    """The dims of fake tensor `val` from outermost to innermost in memory, by stride."""
    if not is_non_overlapping_and_dense_or_false(val):
        raise NotImplementedError(
            f'{B.node.target} of a tensor with strides {val.stride()} is not supported: only '
            'a dense, non-overlapping layout has a storage order. Call .contiguous() first.'
        )
    return sorted(range(val.dim()), key=lambda d: -val.stride(d))


@lowers(torch.ops.aten.resize.default)
def resize(B, node, x, size, memory_format=None):
    """`x`'s storage resized to `size`, keeping elements in storage order and zeroing new ones."""
    sizes, dtype = B.out(node)
    old, new = storage_order(B, x.meta['val']), storage_order(B, node.meta['val'])
    n, m = numel(B, B.shape(x)), numel(B, sizes)
    flat = B.reshape(transposed(B.v(x), old), [n])
    if not static([n, m]):
        # Dynamic sizes: padded by `max(m - n, 0)` zeros, then sliced to `m`
        m = m if isinstance(m, int) else B.sized(m)
        grow = shlo.SubtractOp(B.sized(m), B.sized(n)).result
        grow = shlo.MaxOp(grow, B.const(0, I64)).result
        zero = B.extent([0])
        t = tensor_type([DynamicDim(None)], dtype)
        flat = shlo.DynamicPadOp(t, flat, B.const(0, dtype), zero, B.extent([grow]), zero).result
        flat = B.slice_dim(flat, 0, 0, m)
    elif m < n:
        flat = B.slice_dim(flat, 0, 0, m)
    elif m > n:
        flat = shlo.PadOp(flat, B.const(0, dtype), [0], [m - n], [0]).result
    v = B.reshape(flat, [sizes[d] for d in new])
    return transposed(v, [new.index(d) for d in range(len(sizes))])


@lowers(torch.ops.aten.scalar_tensor.default)
def scalar_tensor(B, node, value, **kwargs):
    _, dtype = B.out(node)
    if isinstance(value, torch.fx.Node):
        return B.operand(value, [], dtype)
    return B.const(value, dtype)


@lowers(
    torch.ops.aten.arange.start_step, torch.ops.aten.arange.start, torch.ops.aten.arange.default
)
def arange(B, node, *args, **kwargs):
    sizes, dtype = B.out(node)
    start, end = (0, args[0]) if node.target == torch.ops.aten.arange.default else args[:2]
    step = args[2] if len(args) > 2 else 1
    # `start + step * i` in a non-float result dtype, else in i64 or the opmath type
    vals = [v.meta['val'] if isinstance(v, torch.fx.Node) else v for v in (start, end, step)]
    integer = all(isinstance(v, (int, torch.SymInt)) for v in vals)
    if not dtype.is_floating_point:
        acc = dtype
    else:
        acc = I64 if integer else opmath(dtype)
    v = B.convert(iota(B, sizes, 0), acc)
    if step != 1:
        v = shlo.MulOp(B.operand(step, sizes, acc), v).result
    if start != 0:
        v = shlo.AddOp(B.operand(start, sizes, acc), v).result
    return B.convert(v, dtype)


@lowers(torch.ops.aten.range.step, torch.ops.aten.range.default)
def range_(B, node, start, end, step=1, **kwargs):
    sizes, dtype = B.out(node)
    # Following ATen's CPU `range_out`: `start + i * step` in its `acc_type`, rounded once
    if dtype.is_floating_point:
        acc = torch.float32 if dtype in F32_ACCUMULATED else torch.float64
    else:
        acc = I64
    i = B.convert(shlo.IotaOp(tensor_type(sizes, I64), 0).result, acc)
    v = shlo.MulOp(i, B.const(step, acc, sizes)).result
    return B.convert(shlo.AddOp(B.const(start, acc, sizes), v).result, dtype)


def points(B, start, end, steps, acc, ends=torch.float64):
    """`linspace` points in dtype `acc`, tensor endpoints converted to `ends` first."""
    sizes = [steps]
    if steps == 1:
        return B.convert(B.operand(start, sizes, ends), acc)
    f64 = torch.float64
    if isinstance(start, torch.fx.Node) or isinstance(end, torch.fx.Node):
        # With tensor endpoints, the step is computed in f64, following `torch._refs.linspace`.
        a, b = (B.convert(B.operand(v, [], ends), f64) for v in (start, end))
        step = shlo.DivOp(shlo.SubtractOp(b, a).result, B.const(steps - 1, f64)).result
        a, b, step = (B.broadcast(B.convert(v, acc), sizes) for v in (a, b, step))
    else:
        a, b = B.const(start, acc, sizes), B.const(end, acc, sizes)
        step = B.const((end - start) / (steps - 1), acc, sizes)
    i = shlo.IotaOp(tensor_type(sizes, I64), 0).result
    left = shlo.SubtractOp(B.const(steps - 1, I64, sizes), i).result
    up = shlo.AddOp(a, shlo.MulOp(step, B.convert(i, acc)).result).result
    down = shlo.SubtractOp(b, shlo.MulOp(step, B.convert(left, acc)).result).result
    # The first half counts up from `start`, the second down from `end`.
    low = compare_values(i, B.const((steps + 1) // 2, I64, sizes), 'LT', I64)
    return shlo.SelectOp(low, up, down).result


@lowers(
    torch.ops.aten.linspace.default,
    torch.ops.aten.linspace.Tensor_Tensor,
    torch.ops.aten.linspace.Tensor_Scalar,
    torch.ops.aten.linspace.Scalar_Tensor,
)
def linspace(B, node, start, end, steps, **kwargs):
    sizes, dtype = B.out(node)
    # A single point is `start`, read through f64 for a tensor `start` and a complex result.
    if steps == 1:
        if dtype.is_complex and isinstance(start, torch.fx.Node):
            return B.convert(B.operand(start, sizes, torch.float64), dtype)
        return B.operand(start, sizes, dtype)
    acc = opmath(dtype)
    if not dtype.is_floating_point and not dtype.is_complex:
        # Following `torch._refs.linspace`: f64 for a tensor endpoint, else the default dtype
        tensor = any(isinstance(v, torch.fx.Node) for v in (start, end))
        acc = torch.float64 if tensor else torch.get_default_dtype()
    return B.convert(points(B, start, end, steps, acc), dtype)


@lowers(
    torch.ops.aten.logspace.default,
    torch.ops.aten.logspace.Tensor_Tensor,
    torch.ops.aten.logspace.Tensor_Scalar,
    torch.ops.aten.logspace.Scalar_Tensor,
)
def logspace(B, node, start, end, steps, base=10.0, **kwargs):
    sizes, dtype = B.out(node)
    if any(isinstance(v, complex) for v in (start, end)):
        # Complex endpoints: `base ** x` in the default complex dtype
        complex_dtype = corresponding_complex_dtype(torch.get_default_dtype())
        x = points(B, start, end, steps, complex_dtype, complex_dtype)
        return B.convert(shlo.PowOp(B.const(base, complex_dtype, sizes), x).result, dtype)
    # `base ** x` over the `linspace` points in f64, rounded once
    f64, ends = torch.float64, torch.float64
    if not (dtype.is_floating_point or dtype.is_complex or dtype == torch.bool):
        # Integer results: float endpoints truncated, tensor ones converted to the result dtype
        start, end = (v if isinstance(v, (int, torch.fx.Node)) else int(v) for v in (start, end))
        ends = dtype
    x = points(B, start, end, steps, f64, ends)
    return B.convert(shlo.PowOp(B.const(base, f64, sizes), x).result, dtype)
