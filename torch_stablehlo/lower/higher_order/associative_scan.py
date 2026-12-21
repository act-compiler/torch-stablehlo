"""`associative_scan` as `generic_associative_scan`'s tree of `combine_fn` applications over the
rows along dim 0.

An up-sweep combines rows at strides 1, 2, 4, ..., and a down-sweep fills in the other rows.
"""

import torch

from ...compare import compare_values
from ...dtypes import I64
from ...graph import call
from .. import lowers
from ..values import add, div, loop, mul, sub
from .operands import operands
from .scan import put, row


def sweep(B, fn, n, s, first, v, sizes, extra):
    """One level: row `q` becomes `fn(row q - s, row q)` for `q = first, first + 2s, ... < n`."""
    gap = add(s, s)

    def body(q, *ys):
        prev = [row(B, y, sub(q, s), z) for y, z in zip(ys, sizes, strict=True)]
        cur = [row(B, y, q, z) for y, z in zip(ys, sizes, strict=True)]
        out = call(B, fn, [*prev, *cur, *extra])
        new = [put(B, y, x, q, z) for y, x, z in zip(ys, out, sizes, strict=True)]
        return [add(q, gap), *new]

    return list(loop(B, [first, *v], lambda q, *v: [compare_values(q, n, 'LT', I64)], body)[1:])


@lowers(torch.ops.higher_order.associative_scan)
def associative_scan(B, node, fn, xs, additional):
    """Inclusive scan of `xs` along dim 0 by `fn`, following `associative_scan_op_dense`."""
    # No RNG state: PyTorch rejects random ops in `combine_fn`.
    extra = operands(B, additional)
    sizes = [B.shape(x)[1:] for x in xs]
    n, one, two, three = B.dim(B.v(xs[0]), 0), *[B.const(c, I64) for c in (1, 2, 3)]

    def up(s, *v):
        return [add(s, s), *sweep(B, fn, n, s, sub(add(s, s), one), v, sizes, extra)]

    def down(s, *v):
        h = div(s, two)
        return [h, *sweep(B, fn, n, h, sub(mul(h, three), one), v, sizes, extra)]

    v = operands(B, xs)
    # Up-sweep: rows `2s - 1, 4s - 1, ...` for `s = 1, 2, 4, ...` while `2s <= n`
    top, *v = loop(B, [one, *v], lambda s, *v: [compare_values(add(s, s), n, 'LE', I64)], up)
    # Down-sweep: rows `3s - 1, 5s - 1, ...` for the same `s`, in reverse
    _, *v = loop(B, [top, *v], lambda s, *v: [compare_values(s, one, 'GT', I64)], down)
    return v
