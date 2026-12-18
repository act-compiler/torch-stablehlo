"""Padding lowerings: constant, reflection, and replication."""

import torch

from ...builder import shape_of, shlo, static
from ...dtypes import I64
from .. import lowers
from ..index.gather import rows_at
from ..index.sizes import splat
from ..values import iota, sub


@lowers(torch.ops.aten.constant_pad_nd.default)
def constant_pad(B, node, x, pad, value=0):
    sizes, dtype = B.out(node)
    rank = len(sizes)
    lo, hi = [0] * rank, [0] * rank
    for i in range(len(pad) // 2):
        lo[rank - 1 - i], hi[rank - 1 - i] = pad[2 * i], pad[2 * i + 1]
    return shlo.PadOp(B.v(x), B.const(value, dtype), lo, hi, [0] * rank).result


def source_rows(B, n, o, lo, reflect=False):
    """i64 [o]: the input row of each output row of a dim of `n` rows padded by `lo` before."""
    rows = sub(iota(B, [o], 0), splat(B, lo, [o]))
    last = sub(B.sized(n), B.const(1, I64))
    if not reflect:
        # Replication clamps `i - lo` to [0, n - 1].
        return shlo.ClampOp(B.const(0, I64), rows, last).result
    # Mirrored about 0, then about the last row
    last = B.broadcast(last, [o])
    return sub(last, shlo.AbsOp(sub(last, shlo.AbsOp(rows).result)).result)


@lowers(
    torch.ops.aten.reflection_pad1d.default,
    torch.ops.aten.reflection_pad2d.default,
    torch.ops.aten.reflection_pad3d.default,
    torch.ops.aten.replication_pad1d.default,
    torch.ops.aten.replication_pad2d.default,
    torch.ops.aten.replication_pad3d.default,
)
def pad(B, node, x, padding):
    """Reflection or replication padding, following `_reflection_or_replication_pad`."""
    reflect = 'reflection' in str(node.target)
    v, (sizes, _) = B.v(x), B.out(node)
    rank = len(sizes)
    # Pads apply from the last dim backward.
    for i in range(len(padding) // 2):
        dim, lo, hi = rank - 1 - i, B.num(padding[2 * i]), B.num(padding[2 * i + 1])
        vs = shape_of(v)
        n, sides = vs[dim], []
        if not static([n, lo, hi]):
            # A dynamic size or pad: one gather of the `source_rows`
            v = rows_at(B, v, source_rows(B, n, sizes[dim], lo, reflect), dim)
            continue
        a, b = -lo, n + hi
        # Each side: the rows past `edge` mirrored, or `edge` repeated
        for p, q, edge in ((a, min(b, 0), 0), (max(a, n), b, n - 1)):
            if q <= p:
                sides.append(None)
            elif reflect:
                rows = B.slice_dim(v, dim, 2 * edge + 1 - q, 2 * edge + 1 - p)
                sides.append(shlo.ReverseOp(rows, [dim]).result)
            else:
                wide = [q - p if d == dim else s for d, s in enumerate(vs)]
                rows = B.slice_dim(v, dim, edge, edge + 1)
                sides.append(B.broadcast(rows, wide, list(range(rank))))
        # Rows [0, n) kept, cropped by a negative pad
        first, last = max(a, 0), min(b, n)
        if (first, last) != (0, n):
            v = B.slice_dim(v, dim, first, last) if first < last else None
        parts = [p for p in (sides[0], v, sides[1]) if p is not None]
        v = shlo.ConcatenateOp(parts, dim).result
    return v
