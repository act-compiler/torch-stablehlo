"""The lowering state `Builder`, the MLIR types of PyTorch dtypes, and shared lowering helpers."""

import math
from contextlib import contextmanager

import numpy as np
import torch
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo as shlo

from .assume import assume
from .dtypes import F32_ACCUMULATED, FP4, I64, STORAGE_DTYPES
from .sizes import DYNAMIC, DynamicDim, Sizes, same, scalar_dtype, shape_of, size, static

SIGNLESS = {
    torch.bool: 1,
    torch.int2: 2,
    torch.int4: 4,
    torch.int8: 8,
    torch.int16: 16,
    torch.int32: 32,
    torch.int64: 64,
}
UNSIGNED = {
    torch.uint2: 2,
    torch.uint4: 4,
    torch.uint8: 8,
    torch.uint16: 16,
    torch.uint32: 32,
    torch.uint64: 64,
}
FLOATS = {
    torch.float16: 'F16Type',
    torch.bfloat16: 'BF16Type',
    torch.float32: 'F32Type',
    torch.float64: 'F64Type',
    torch.float8_e4m3fn: 'Float8E4M3FNType',
    torch.float8_e5m2: 'Float8E5M2Type',
    torch.float8_e4m3fnuz: 'Float8E4M3FNUZType',
    torch.float8_e5m2fnuz: 'Float8E5M2FNUZType',
    torch.float8_e8m0fnu: 'Float8E8M0FNUType',
}
COMPLEX = {torch.complex64: torch.float32, torch.complex128: torch.float64}
REDUCE_OPS = {'add': shlo.AddOp, 'max': shlo.MaxOp, 'min': shlo.MinOp, 'mul': shlo.MulOp}


def storage_dtype(dtype):
    """The dtype that stores torch `dtype`: its `STORAGE_DTYPES` entry, else `dtype` itself."""
    return STORAGE_DTYPES[dtype][0] if dtype in STORAGE_DTYPES else dtype


def element_type(dtype):
    """The MLIR element type of `dtype`, warning when `STORAGE_DTYPES` maps it."""
    if dtype in STORAGE_DTYPES:
        assume(dtype, STORAGE_DTYPES[dtype][1])
    return stablehlo_element_type(storage_dtype(dtype))


def stablehlo_element_type(dtype):
    """The MLIR element type of `dtype`, raising if StableHLO has none."""
    if dtype == FP4:
        # Stored as PyTorch stores it, two values per byte
        return ir.IntegerType.get_unsigned(8)
    if dtype in SIGNLESS:
        return ir.IntegerType.get_signless(SIGNLESS[dtype])
    if dtype in UNSIGNED:
        return ir.IntegerType.get_unsigned(UNSIGNED[dtype])
    if dtype in FLOATS:
        return getattr(ir, FLOATS[dtype]).get()
    if dtype in COMPLEX:
        return ir.ComplexType.get(stablehlo_element_type(COMPLEX[dtype]))
    raise NotImplementedError(f'{dtype} is not supported: StableHLO has no such element type.')


def tensor_type(sizes, dtype):
    """The ranked tensor type of `sizes` and `dtype`, with `?` for each dynamic dimension."""
    return ir.RankedTensorType.get(
        [s if isinstance(s, int) else DYNAMIC for s in sizes], element_type(dtype)
    )


def unpacked_fp4_type(t):
    """The `f4E2M1FN` type of fp4 byte type `t`: a new last dimension of 2, the low nibble first."""
    return ir.RankedTensorType.get([*ir.RankedTensorType(t).shape, 2], ir.Float4E2M1FNType.get())


def unpack_fp4(x):
    """The fp4 bytes `x` unpacked into `f4E2M1FN` values, as `@main` takes and returns them."""
    return shlo.BitcastConvertOp(unpacked_fp4_type(x.type), x).result


def opmath(dtype):
    """PyTorch's opmath type for `dtype`: f32 for bf16 and f16, else `dtype`."""
    return torch.float32 if dtype in F32_ACCUMULATED else dtype


def init_value(kind, dtype):
    """The identity element of reduction `kind` in `dtype`."""
    if kind == 'add':
        return 0
    if kind == 'mul':
        return 1
    if dtype == torch.bool:
        return kind == 'min'
    if dtype.is_floating_point:
        return -math.inf if kind == 'max' else math.inf
    info = torch.iinfo(dtype)
    return info.min if kind == 'max' else info.max


def dtype_of(x):
    """The PyTorch dtype of MLIR value `x`."""
    e = ir.RankedTensorType(x.type).element_type
    return next(
        d for d in (*SIGNLESS, *UNSIGNED, *FLOATS, *COMPLEX) if stablehlo_element_type(d) == e
    )


def constant(value, dtype, sizes=()):
    """A splat constant of `value` with `sizes` and `dtype`, not memoized, for use in a region."""
    t = tensor_type(sizes, dtype)
    if dtype.is_complex:
        kind = np.complex64 if storage_dtype(dtype) == torch.complex64 else np.complex128
        attr = ir.DenseElementsAttr.get(np.full([], value, dtype=kind), type=t)
    else:
        e = element_type(dtype)
        if dtype.is_floating_point:
            a = ir.FloatAttr.get(e, float(value))
        else:
            a = ir.IntegerAttr.get(e, int(bool(value) if dtype == torch.bool else value))
        attr = ir.DenseElementsAttr.get_splat(t, a)
    return shlo.ConstantOp(attr).result


@contextmanager
def region(r, *types):
    """Append a block with arguments of `types` to region `r`, and yield them, inserting there."""
    block = r.blocks.append(*types)
    with ir.InsertionPoint(block):
        yield block.arguments


class Builder(Sizes):
    """The lowering state: each FX node's value, memoized constants, and the node being lowered."""

    def __init__(self):
        self.env = {}
        self.memo = {}
        self.node = None
        # Each size symbol's i64 scalar, or where to read it
        self.syms = {}
        # The current RNG state, when the program has random ops
        self.rng = None
        # `decomp.table()`, once a `lower_fun` lowering needs it
        self.table = None

    # Values, sizes, and dtypes of FX arguments
    def v(self, a):
        return self.env[a]

    def shape(self, a):
        return [size(d) for d in a.meta['val'].shape]

    def dtype(self, a):
        val = a.meta['val']
        return val.dtype if isinstance(val, torch.Tensor) else scalar_dtype(val)

    def out(self, node, i=None):
        val = node.meta['val'] if i is None else node.meta['val'][i]
        return [size(d) for d in val.shape], val.dtype

    # Constants
    def const(self, value, dtype, sizes=()):
        """A memoized splat constant of `value` with `sizes` and `dtype`, rounded once."""
        if not static(sizes):
            return self.broadcast(self.const(value, dtype), sizes)
        key = ('const', repr(value), dtype, tuple(sizes))
        if key not in self.memo:
            self.memo[key] = constant(value, dtype, sizes)
        return self.memo[key]

    # Shape ops, reading sizes and dtypes from the value's type
    def reshape(self, x, sizes):
        if not static(sizes):
            if same(shape_of(x), sizes):
                return x
            t = tensor_type(sizes, dtype_of(x))
            return shlo.DynamicReshapeOp(t, x, self.extent(sizes)).result
        t = ir.RankedTensorType.get(list(sizes), ir.RankedTensorType(x.type).element_type)
        return x if t == x.type else shlo.ReshapeOp(t, x).result

    def broadcast(self, x, sizes, dims=None):
        """`x` broadcast to `sizes`, its dimensions mapped to `dims`, by default the trailing ones."""
        xs = shape_of(x)
        if dims is None:
            dims = list(range(len(sizes) - len(xs), len(sizes)))
        if same(xs, sizes) and dims == list(range(len(sizes))):
            return x
        if not static(sizes):
            t = tensor_type(sizes, dtype_of(x))
            return shlo.DynamicBroadcastInDimOp(t, x, self.extent(sizes), dims).result
        t = ir.RankedTensorType.get(list(sizes), ir.RankedTensorType(x.type).element_type)
        return shlo.BroadcastInDimOp(t, x, dims).result

    def convert(self, x, dtype):
        if ir.RankedTensorType(x.type).element_type == element_type(dtype):
            return x
        return shlo.ConvertOp(tensor_type(shape_of(x), dtype), x).result

    def operand(self, a, sizes, dtype):
        """FX argument or Python scalar `a`, converted to `dtype` and broadcast to `sizes`."""
        if not isinstance(a, torch.fx.Node):
            return self.const(a, dtype, sizes)
        return self.broadcast(self.convert(self.v(a), dtype), sizes)

    def window(self, x, dim, start, count, sizes):
        """`count` indices of `x` along `dim` from `start`, as one `dynamic_gather` into `sizes`.

        `start` and `count` are each an int, a `DynamicDim`, or an i64 scalar.
        """
        dims = list(range(len(sizes)))
        at = self.extent([start if d == dim else 0 for d in dims])
        span = self.extent([count if d == dim else self.dim(x, d) for d in dims])
        nums = shlo.GatherDimensionNumbers.get(dims, [], [], [], dims, 0)
        t = tensor_type(sizes, dtype_of(x))
        return shlo.DynamicGatherOp(x, at, span, nums, results=[t]).result

    def slice_dim(self, x, dim, start, limit, stride=1, sizes=None):
        """`x` sliced to `start:limit:stride` along `dim`, its bounds ints or i64 scalars.

        When `x` or a bound is dynamic, the slice is one `dynamic_gather`: `window` for stride 1,
        else a gather of every `stride`-th index. The result has `sizes` when given.
        """
        xs = shape_of(x)
        dims = list(range(len(xs)))
        dim = dims[dim]
        bounds = static([start, limit])
        if static(xs) and bounds:
            starts, limits, strides = [0] * len(xs), list(xs), [1] * len(xs)
            starts[dim], limits[dim], strides[dim] = start, limit, stride
            return shlo.SliceOp(x, starts, limits, strides).result
        if bounds:
            count = -(-(limit - start) // stride)
        else:
            count = shlo.SubtractOp(self.sized(limit), self.sized(start)).result
            if stride != 1:
                # Rounded up to a whole number of strides
                count = shlo.AddOp(count, self.const(stride - 1, I64)).result
                count = shlo.DivOp(count, self.const(stride, I64)).result
        if sizes is None:
            sizes = list(xs)
            sizes[dim] = count if bounds else DynamicDim(None)
        if stride == 1:
            return self.window(x, dim, start, count, sizes)
        at = shlo.DynamicIotaOp(tensor_type([count], I64), self.extent([count]), 0).result
        at = shlo.MulOp(at, self.const(stride, I64, [count])).result
        at = shlo.AddOp(at, self.broadcast(self.sized(start), [count])).result
        rest = [d for d in dims if d != dim]
        nums = shlo.GatherDimensionNumbers.get(rest, [dim], [], [], [dim], 1)
        # One element per index, or none for an empty slice
        count = min(count, 1) if bounds else shlo.MinOp(count, self.const(1, I64)).result
        span = self.extent([count if d == dim else s for d, s in enumerate(xs)])
        t = tensor_type(sizes, dtype_of(x))
        return shlo.DynamicGatherOp(x, at, span, nums, results=[t]).result

    def kept(self, r, dims, keepdim):
        """Reduced `r` with the sorted `dims` restored as size 1 when `keepdim`."""
        if not keepdim:
            return r
        # Each dynamic dimension is read from `r`.
        sizes = [
            self.dim(r, i) if isinstance(s, DynamicDim) else s for i, s in enumerate(shape_of(r))
        ]
        for d in dims:
            sizes.insert(d, 1)
        return self.reshape(r, sizes)

    def back(self, r, xs, dims):
        """Reduced `r` broadcast back over `xs`."""
        return self.broadcast(r, xs, [i for i in range(len(xs)) if i not in dims])

    def reduce(self, x, dims, kind):
        """`x` reduced by `kind` over `dims`, and the remaining sizes.

        A bf16 or f16 sum or product accumulates in f32 and is converted back, as ATen's `acc_type`
        specifies.
        """
        xs, dtype = shape_of(x), dtype_of(x)
        rs = [s for i, s in enumerate(xs) if i not in dims]
        acc = opmath(dtype) if kind in ('add', 'mul') else dtype
        init = self.const(init_value(kind, acc), acc)
        op = shlo.ReduceOp([tensor_type(rs, acc)], [self.convert(x, acc)], [init], sorted(dims))
        with region(op.regions[0], *[tensor_type([], acc)] * 2) as (a, b):
            shlo.ReturnOp([REDUCE_OPS[kind](a, b).result])
        return self.convert(op.result, dtype), rs

    def opmath(self, operands, build, results=None, exact=()):
        """`build()` in the opmath type, as in PyTorch's `pw_cast_for_opmath` decompositions.

        Each FX node in `operands`, except those in `exact`, is converted once to its opmath type
        while `build` runs, and each result is converted back once to its dtype in `results`.
        """
        if results is None:
            results = [self.out(self.node)]
        wide = [
            a for a in dict.fromkeys(operands) if isinstance(a, torch.fx.Node) and a not in exact
        ]
        saved = {a: self.env[a] for a in wide}
        for a in wide:
            self.env[a] = self.convert(self.v(a), opmath(self.dtype(a)))
        out = build()
        out = list(out) if isinstance(out, (list, tuple)) else [out]
        out = [self.convert(v, d) for v, (_, d) in zip(out, results, strict=True)]
        self.env.update(saved)
        return out[0] if len(out) == 1 else tuple(out)
