"""Elementwise scalar helpers for real and complex values of any shape."""

from ...builder import dtype_of, shlo


def real(x):
    return shlo.RealOp(x).result if dtype_of(x).is_complex else x


def imag(x):
    return shlo.ImagOp(x).result
