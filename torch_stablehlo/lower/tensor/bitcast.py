"""`view.dtype`: a tensor's bytes reinterpreted as another dtype, with its last dim rescaled."""

import torch

from ...builder import dtype_of, shlo, storage_dtype, tensor_type
from .. import lowers

U8 = torch.uint8
# Dtypes viewed through one byte each: bool and the sub-byte integers
BYTES = {
    torch.bool: U8,
    torch.int2: torch.int8,
    torch.int4: torch.int8,
    torch.uint2: U8,
    torch.uint4: U8,
}


def units(B, v, xs, dtype):
    """`v` of shape `xs` as elements of its `unit` dtype, and the resulting shape."""
    if dtype in BYTES:
        return B.convert(v, BYTES[dtype]), xs
    if dtype.is_complex:
        # Real and imaginary parts on a new last dim, in f16 for complex32
        real = dtype.to_real()
        parts = [
            B.reshape(B.convert(op(v).result, real), [*xs, 1]) for op in (shlo.RealOp, shlo.ImagOp)
        ]
        return shlo.ConcatenateOp(parts, len(xs)).result, [*xs, 2]
    return v, xs


def unit(dtype):
    """The element dtype whose bytes `dtype` is viewed through."""
    if dtype in BYTES:
        return BYTES[dtype]
    return dtype.to_real() if dtype.is_complex else dtype


@lowers(torch.ops.aten.view.dtype)
def view_dtype(B, node, x, dtype):
    sizes, dtype = B.out(node)
    src = B.dtype(x)
    if src == dtype:
        return B.v(x)
    # ATen's `view_dtype`: the bytes regrouped along the last dim, in memory order
    v, xs = units(B, B.v(x), B.shape(x), src)
    to, ys = unit(dtype), [*sizes, 2] if dtype.is_complex else sizes
    if unit(src).itemsize == to.itemsize:
        v = B.reshape(v, ys)
    else:
        # Each element's bytes as ui8 on a new last dim
        size = unit(src).itemsize
        if size == 1:
            v = B.reshape(shlo.BitcastConvertOp(tensor_type(xs, U8), v).result, [*xs, 1])
        else:
            v = shlo.BitcastConvertOp(tensor_type([*xs, size], U8), v).result
        v = B.reshape(v, [*ys, to.itemsize])
        v = B.reshape(v, ys) if to.itemsize == 1 else v
    if dtype_of(v) != storage_dtype(to):
        v = shlo.BitcastConvertOp(tensor_type(ys, to), v).result
    if dtype in BYTES:
        return B.convert(v, dtype)
    if dtype.is_complex:
        # Each part in the real dtype of the complex storage dtype
        part = storage_dtype(dtype).to_real()
        re, im = (
            B.convert(B.reshape(B.slice_dim(v, len(sizes), i, i + 1), sizes), part) for i in (0, 1)
        )
        return shlo.ComplexOp(re, im).result
    return v
