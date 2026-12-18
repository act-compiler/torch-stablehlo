"""Fused LSTM and GRU cells, computed in the opmath type."""

import torch

from ...builder import shlo
from .. import lowers
from ..values import add, mul, sub
from .norm import outs


def split(B, v, n, h):
    """The `n` gates [rows, h] of value `v` [rows, n * h]."""
    return [B.slice_dim(v, 1, i * h, (i + 1) * h) for i in range(n)]


def gates(B, sizes, n, h, *terms):
    """The `n` gates [rows, h] of the sum of `terms`, skipping None and broadcasting biases."""
    vs = [B.broadcast(B.v(t), sizes) for t in terms if t is not None]
    total = vs[0]
    for v in vs[1:]:
        total = add(total, v)
    return split(B, total, n, h)


@lowers(torch.ops.aten._thnn_fused_lstm_cell.default)
def lstm_cell(B, node, ig, hg, cx, ib=None, hb=None):
    """ATen's CUDA kernel in the opmath type: `hy`, `cy`, and the activated gates, rounded once."""
    sizes, h = B.shape(ig), B.shape(cx)[1]

    def body():
        pre = gates(B, sizes, 4, h, ig, hg, ib, hb)
        i, f, o = (shlo.LogisticOp(pre[j]).result for j in (0, 1, 3))
        g = shlo.TanhOp(pre[2]).result
        cy = add(mul(f, B.v(cx)), mul(i, g))
        hy = mul(o, shlo.TanhOp(cy).result)
        return hy, cy, shlo.ConcatenateOp([i, f, g, o], 1).result

    return B.opmath([ig, hg, cx, ib, hb], body, outs(B, node, 3))


@lowers(torch.ops.aten._thnn_fused_gru_cell.default)
def gru_cell(B, node, ig, hg, hx, ib=None, hb=None):
    """ATen's CUDA kernel in the opmath type: `hy` and the workspace `[r, z, n, hx, hn + hbn]`."""
    sizes, h = B.shape(ig), B.shape(hx)[1]

    def body():
        r, z = (shlo.LogisticOp(g).result for g in gates(B, sizes, 3, h, ig, hg, ib, hb)[:2])
        inn = gates(B, sizes, 3, h, ig, ib)[2]
        hn = gates(B, sizes, 3, h, hg, hb)[2]
        n = shlo.TanhOp(add(inn, mul(r, hn))).result
        hy = add(n, mul(z, sub(B.v(hx), n)))
        return hy, shlo.ConcatenateOp([r, z, n, B.v(hx), hn], 1).result

    return B.opmath([ig, hg, hx, ib, hb], body, outs(B, node, 2))


@lowers(torch.ops.aten._pack_padded_sequence.default)
def pack_padded(B, node, *args):
    raise NotImplementedError(
        f'{node.target} is not supported: its fake kernel declares padded rows and batch sizes '
        'in the input dtype, but the real kernel returns packed rows and int64 batch sizes.'
    )
