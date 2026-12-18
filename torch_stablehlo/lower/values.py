"""Helpers that the lowerings share: iotas, transposes, and elementwise ops."""

from ..builder import shlo, static, tensor_type
from ..dtypes import I64


def iota(B, sizes, dim):
    """i64 indices along `dim` of shape `sizes`, by `dynamic_iota` if a dimension is dynamic."""
    if static(sizes):
        return shlo.IotaOp(tensor_type(sizes, I64), dim).result
    return shlo.DynamicIotaOp(tensor_type(sizes, I64), B.extent(sizes), dim).result


def transposed(v, perm):
    """`v` transposed by `perm`, unless `perm` is the identity."""
    return v if perm == sorted(perm) else shlo.TransposeOp(v, perm).result


# Elementwise ops on values of the same shape
def mul(a, b):
    return shlo.MulOp(a, b).result
