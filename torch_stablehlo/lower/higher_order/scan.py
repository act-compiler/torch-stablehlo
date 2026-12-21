"""`scan` and `map_impl`: a subgraph applied to each row along dim 0, in one `stablehlo.while`.

Each step writes its outputs as one row of the stacked results.
"""

import torch

from ...builder import shape_of, shlo, static
from ...compare import compare_values
from ...dtypes import I64
from ...graph import call
from .. import lowers
from ..values import add, loop
from .operands import operands, state


def row(B, x, i, sizes):
    """Row `i` of `x` along dim 0, reshaped to `sizes`, for an i64 scalar `i`."""
    xs = shape_of(x)
    if static(xs[1:]):
        starts = [i, *[B.const(0, I64)] * (len(xs) - 1)]
        v = shlo.DynamicSliceOp(x, starts, [1, *xs[1:]]).result
    else:
        v = B.slice_dim(x, 0, i, add(i, B.const(1, I64)))
    return B.reshape(v, sizes)


def put(B, x, v, i, sizes):
    """`x` with row `i` along dim 0 replaced by `v`, which has shape `sizes`."""
    starts = [i, *[B.const(0, I64)] * len(sizes)]
    return shlo.DynamicUpdateSliceOp(x, B.reshape(v, [1, *sizes]), starts).result


def row_loop(B, node, n, carry, bufs, sizes, step):
    """The final carry and `bufs` after `step` on rows `0..n-1`, writing row `i` of each buffer."""
    rng = state(B, node)
    k, m = len(carry), len(bufs)
    rngs = [rng] if rng is not None else []

    def body(i, *s):
        c, b, r = s[:k], s[k : k + m], s[k + m :]
        out = step(i, c, b, r[0] if r else None)
        new = [put(B, x, v, i, z) for x, v, z in zip(b, out[k : k + m], sizes, strict=True)]
        return [add(i, B.const(1, I64)), *out[:k], *new, *out[k + m :]]

    out = loop(
        B,
        [B.const(0, I64), *carry, *bufs, *rngs],
        lambda i, *s: [compare_values(i, n, 'LT', I64)],
        body,
    )
    if rng is not None:
        B.rng = out[-1]
    return list(out[1 : 1 + k + m])


def sliced(B, xs, i):
    """Row `i` of each FX node in `xs`."""
    return [row(B, B.v(x), i, B.shape(x)[1:]) for x in xs]


def stacked(B, node, first):
    """Zero-filled buffers for `node`'s results from index `first` on, and their row shapes."""
    count = len(node.meta['val'])
    outs = [B.out(node, j) for j in range(first, count)]
    return [B.const(0, d, s) for s, d in outs], [s[1:] for s, _ in outs]


@lowers(torch.ops.higher_order.scan)
def scan(B, node, fn, init, xs, additional):
    """The final carry and stacked outputs of `fn` on the rows of `xs`, following `generic_scan`."""
    k, extra = len(init), operands(B, additional)
    bufs, sizes = stacked(B, node, k)

    def step(i, c, b, r):
        return call(B, fn, [*c, *sliced(B, xs, i), *extra], r)

    return row_loop(B, node, B.dim(B.v(xs[0]), 0), operands(B, init), bufs, sizes, step)


@lowers(torch.ops.higher_order.map_impl)
def map_impl(B, node, fn, xs, args):
    """`fn(*x_i, *args)` over the rows `x_i` of `xs`, stacked, following `map_dense`."""
    extra = operands(B, args)
    bufs, sizes = stacked(B, node, 0)

    def step(i, c, b, r):
        return call(B, fn, [*sliced(B, xs, i), *extra], r)

    return row_loop(B, node, B.dim(B.v(xs[0]), 0), [], bufs, sizes, step)
