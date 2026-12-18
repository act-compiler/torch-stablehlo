"""Reductions over dims: sums, products, means, extrema, `any`, `all`, and `hash_tensor`."""

import math
from functools import reduce

import torch

from ...builder import init_value, ir, opmath, region, shape_of, shlo, size, static, tensor_type
from ...compare import compare_values
from ...dtypes import I64, NONNEGATIVE
from .. import lowers
from ..values import iota

# Reductions by target: the combining op
KINDS = {
    torch.ops.aten.sum.dim_IntList: 'add',
    torch.ops.aten.sum.default: 'add',
    torch.ops.aten.prod.default: 'mul',
    torch.ops.aten.prod.dim_int: 'mul',
    torch.ops.aten.amax.default: 'max',
    torch.ops.aten.max.default: 'max',
    torch.ops.aten.amin.default: 'min',
    torch.ops.aten.min.default: 'min',
}


def wrap_dims(dims, rank):
    """`dims` wrapped by `rank`, sorted and unique, or every dim when None or empty."""
    if dims is None or (isinstance(dims, (list, tuple)) and len(dims) == 0):
        return list(range(rank))
    if isinstance(dims, int):
        dims = [dims]
    return sorted({d % rank for d in dims}) if rank else []


def count(B, xs, dims):
    """The product of the sizes `xs` at `dims`, as an int or an i64 scalar."""
    ns = [xs[d] for d in dims]
    if static(ns):
        return math.prod(ns)
    return reduce(lambda a, b: shlo.MulOp(a, b).result, [B.sized(n) for n in ns])


def filled(B, n, dtype, sizes):
    """Number `n`, a Python number or a 0-dim value, broadcast in `dtype` over `sizes`."""
    if isinstance(n, ir.Value):
        return B.broadcast(B.convert(n, dtype), sizes)
    return B.const(n, dtype, sizes)


def along(B, x, dim):
    """`x`'s value, shape, and wrapped `dim`, flattened when `dim` is None."""
    if dim is None:
        n = size(x.meta['val'].numel())
        return B.reshape(B.v(x), [n]), [n], 0
    xs = B.shape(x)
    if not xs:
        # A 0-dim `x` as one element
        return B.reshape(B.v(x), [1]), [1], 0
    return B.v(x), xs, dim % len(xs)


@lowers(*KINDS)
def reduction(B, node, x, dims=None, keepdim=False, dtype=None):
    """`x` reduced to the result dtype, a bf16 or f16 sum or product accumulating in f32."""
    out = B.out(node)[1]
    xs = B.shape(x)
    dims = wrap_dims(dims, len(xs))
    # An input of another dtype is converted once to the result's opmath type.
    v = B.v(x) if B.dtype(x) == out else B.convert(B.v(x), opmath(out))
    r, _ = B.reduce(v, dims, KINDS[node.target])
    return B.kept(B.convert(r, out), dims, keepdim)


@lowers(torch.ops.aten._aminmax.default, torch.ops.aten._aminmax.dim)
def aminmax(B, node, x, dim=None, keepdim=False):
    # `_aminmax` is the legacy name of `aminmax`.
    dims = wrap_dims(dim, len(B.shape(x)))
    pair = [B.reduce(B.v(x), dims, kind)[0] for kind in ('min', 'max')]
    return tuple(B.kept(r, dims, keepdim) for r in pair)


@lowers(
    torch.ops.aten.any.default,
    torch.ops.aten.any.dim,
    torch.ops.aten.any.dims,
    torch.ops.aten.all.default,
    torch.ops.aten.all.dim,
    torch.ops.aten.all.dims,
)
def any_all(B, node, x, dims=None, keepdim=False):
    xs = B.shape(x)
    dims = wrap_dims(dims, len(xs))
    v = B.v(x)
    if B.dtype(x) != torch.bool:
        v = compare_values(v, B.const(0, B.dtype(x), xs), 'NE', B.dtype(x))
    kind = 'max' if 'any' in str(node.target) else 'min'
    r, _ = B.reduce(v, dims, kind)
    # Bool, or uint8 for a uint8 input, following `torch._refs.any`
    return B.kept(B.convert(r, B.out(node)[1]), dims, keepdim)


@lowers(torch.ops.aten.mean.dim, torch.ops.aten.mean.default)
def mean(B, node, x, dims=None, keepdim=False, dtype=None):
    """The sum in the result's opmath type, divided by the element count."""
    out = B.out(node)[1]
    acc = opmath(out)
    xs = B.shape(x)
    dims = wrap_dims(dims, len(xs))
    r, _ = B.reduce(B.convert(B.v(x), acc), dims, 'add')
    rs = [s for i, s in enumerate(xs) if i not in dims]
    r = shlo.DivOp(r, filled(B, count(B, xs, dims), acc, rs)).result
    return B.kept(B.convert(r, out), dims, keepdim)


@lowers(
    torch.ops.aten.argmax.default,
    torch.ops.aten.argmin.default,
    torch.ops.aten.max.dim,
    torch.ops.aten.min.dim,
)
def extreme(B, node, x, dim=None, keepdim=False):
    """The index, or value and index, of the first max or min along `dim`, NaN taking precedence."""
    dtype = B.dtype(x)
    v, xs, dim = along(B, x, dim)
    kind = 'max' if 'max' in str(node.target) else 'min'
    idx = iota(B, xs, dim)
    rs = [s for i, s in enumerate(xs) if i != dim]
    init = [B.const(init_value(kind, dtype), dtype), B.const(0, I64)]
    op = shlo.ReduceOp([tensor_type(rs, dtype), tensor_type(rs, I64)], [v, idx], init, [dim])
    sv, si = tensor_type([], dtype), tensor_type([], I64)
    with region(op.regions[0], sv, si, sv, si) as (a, ia, b, ib):
        better = compare_values(a, b, 'GT' if kind == 'max' else 'LT', dtype)
        same = compare_values(a, b, 'EQ', dtype)
        if dtype.is_floating_point:
            # NaN beats a number and ties with another NaN.
            nan_a = compare_values(a, a, 'NE', dtype)
            nan_b = compare_values(b, b, 'NE', dtype)
            number_b = compare_values(b, b, 'EQ', dtype)
            better = shlo.OrOp(better, shlo.AndOp(nan_a, number_b).result).result
            same = shlo.OrOp(same, shlo.AndOp(nan_a, nan_b).result).result
        first = compare_values(ia, ib, 'LT', I64)
        pick = shlo.OrOp(better, shlo.AndOp(same, first).result).result
        shlo.ReturnOp([shlo.SelectOp(pick, a, b).result, shlo.SelectOp(pick, ia, ib).result])
    if isinstance(node.meta['val'], torch.Tensor):
        return B.reshape(op.results[1], B.out(node)[0])
    sizes, _ = B.out(node, 0)
    return (B.reshape(op.results[0], sizes), B.reshape(op.results[1], sizes))


@lowers(torch.ops.aten.hash_tensor.default)
def hash_tensor(B, node, x, dim=(), keepdim=False, mode=0):
    """ATen's `hash_tensor`: the xor of each element's 64 bits over `dim`."""
    if mode != 0:
        raise NotImplementedError(
            f'{node.target} with mode={mode} is not supported: ATen defines only mode 0 '
            '(xor_sum). Pass mode=0.'
        )
    # Floats are widened to f64, signed integers sign-extended, and the rest zero-extended.
    dtype, u64 = B.dtype(x), torch.uint64
    v, sizes = B.v(x), shape_of(B.v(x))
    if dtype in NONNEGATIVE:
        v = B.convert(v, u64)
    else:
        wide = torch.float64 if dtype.is_floating_point else I64
        v = shlo.BitcastConvertOp(tensor_type(sizes, u64), B.convert(v, wide)).result
    dims = wrap_dims(dim, len(sizes))
    kept = [s for i, s in enumerate(sizes) if i not in dims]
    op = shlo.ReduceOp([tensor_type(kept, u64)], [v], [B.const(0, u64)], dims)
    with region(op.regions[0], *[tensor_type([], u64)] * 2) as (p, q):
        shlo.ReturnOp([shlo.XorOp(p, q).result])
    return B.kept(op.result, dims, keepdim)
