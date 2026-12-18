"""Helpers that the lowerings share: iotas and elementwise ops."""

from ..builder import shlo, static, tensor_type
from ..dtypes import I64


def iota(B, sizes, dim):
    """i64 indices along `dim` of shape `sizes`, by `dynamic_iota` if a dimension is dynamic."""
    if static(sizes):
        return shlo.IotaOp(tensor_type(sizes, I64), dim).result
    return shlo.DynamicIotaOp(tensor_type(sizes, I64), B.extent(sizes), dim).result


# Elementwise ops on values of the same shape
def mul(a, b):
    return shlo.MulOp(a, b).result
