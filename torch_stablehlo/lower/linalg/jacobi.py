"""Hermitian matrices read from one triangle."""

from ...builder import dtype_of, shape_of, shlo
from ..values import add, iota, select
from .matrix import band, cmp, mH
from .scalar import imag, real


def mirrored(B, v, lower):
    """Hermitian matrix from one triangle of `v`, ignoring the diagonal's imaginary part."""
    sym = add(band(B, v, 0, lower), mH(band(B, v, -1 if lower else 1, lower)))
    if not dtype_of(v).is_complex:
        return sym
    xs = shape_of(v)
    r, im = len(xs), imag(sym)
    diag = cmp(iota(B, xs, r - 2), iota(B, xs, r - 1), 'EQ')
    return shlo.ComplexOp(real(sym), select(diag, B.const(0, dtype_of(im), xs), im)).result
