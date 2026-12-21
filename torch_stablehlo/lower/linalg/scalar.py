"""Elementwise scalar helpers for real and complex values of any shape."""

from ...builder import dtype_of, shape_of, shlo
from ..values import add, div, mul, select
from .matrix import cmp


def neg(x):
    return shlo.NegOp(x).result


def absv(x):
    return shlo.AbsOp(x).result


def sign_of(B, x, y):
    """Fortran `SIGN(x, y)`: `|x|` with the sign of `y`."""
    ax = absv(x)
    return select(cmp(y, B.const(0, dtype_of(y), shape_of(y)), 'GE'), ax, neg(ax))


def real(x):
    return shlo.RealOp(x).result if dtype_of(x).is_complex else x


def imag(x):
    return shlo.ImagOp(x).result


def abs2(x):
    """Squared magnitude `|x|^2`, as `re^2 + im^2` for complex `x`."""
    if not dtype_of(x).is_complex:
        return mul(x, x)
    re, im = real(x), imag(x)
    return add(mul(re, re), mul(im, im))


def div_real(x, s):
    """Divide the real and imaginary parts of complex `x` by real `s`."""
    return shlo.ComplexOp(div(real(x), s), div(imag(x), s)).result


def mul_real(x, s):
    """Multiply `x`, or each part of a complex `x`, by real `s`."""
    if not dtype_of(x).is_complex:
        return mul(x, s)
    return shlo.ComplexOp(mul(real(x), s), mul(imag(x), s)).result


def cabs1(x):
    """LAPACK `CABS1`: `|re| + |im|` for complex `x`, `|x|` for real `x`."""
    if not dtype_of(x).is_complex:
        return absv(x)
    return add(absv(real(x)), absv(imag(x)))


def lapy2(B, x, y):
    """LAPACK `dlapy2`: `sqrt(x^2 + y^2)` without unnecessary overflow."""
    xa, ya = absv(x), absv(y)
    w, z = shlo.MaxOp(xa, ya).result, shlo.MinOp(xa, ya).result
    s = shape_of(x)
    one, zero = B.const(1, dtype_of(x), s), B.const(0, dtype_of(x), s)
    q = div(z, w)
    scaled = mul(w, shlo.SqrtOp(add(one, mul(q, q))).result)
    return select(cmp(z, zero, 'EQ'), w, scaled)


def lapy3(B, x, y, z):
    """LAPACK `dlapy3`: `sqrt(x^2 + y^2 + z^2)` without unnecessary overflow."""
    xa, ya, za = absv(x), absv(y), absv(z)
    w = shlo.MaxOp(shlo.MaxOp(xa, ya).result, za).result
    zero = B.const(0, dtype_of(x), shape_of(x))
    qx, qy, qz = div(xa, w), div(ya, w), div(za, w)
    q = add(add(mul(qx, qx), mul(qy, qy)), mul(qz, qz))
    scaled = mul(w, shlo.SqrtOp(q).result)
    return select(cmp(w, zero, 'EQ'), add(add(xa, ya), za), scaled)
