"""Fused LSTM and GRU cell backward ops in the opmath type, from the forward op's saved gates."""

import torch

from ...builder import opmath, shlo
from .. import lowers
from ..values import add, mul, sub
from .norm import outs
from .rnn import split


def bias_grad(B, gates, has_bias):
    """The bias gradient: the rounded gate gradients summed over rows, or None without a bias."""
    return B.reduce(gates, [0], 'add')[0] if has_bias else None


@lowers(torch.ops.aten._thnn_fused_lstm_cell_backward_impl.default)
def lstm_cell_backward(B, node, gh, gc, cx, cy, workspace, has_bias):
    """ATen's CUDA kernel in the opmath type.

    It reads the activated gates `[i, f, g, o]` from `workspace`.
    """
    sizes = B.shape(cx)
    acc = opmath(B.dtype(cx))

    def body():
        one = B.const(1, acc, sizes)
        # An absent `gh` or `gc` is 0.
        g_h, g_c = (B.const(0, acc, sizes) if a is None else B.v(a) for a in (gh, gc))
        i, f, g, o = split(B, B.v(workspace), 4, sizes[1])
        t = shlo.TanhOp(B.v(cy)).result
        # The gradient through the cell state
        c = add(mul(mul(g_h, o), sub(one, mul(t, t))), g_c)
        sigmoid = lambda v, gate: mul(mul(v, sub(one, gate)), gate)
        gates = [
            sigmoid(mul(c, g), i),
            sigmoid(mul(c, B.v(cx)), f),
            mul(mul(c, i), sub(one, mul(g, g))),
            sigmoid(mul(g_h, t), o),
        ]
        return shlo.ConcatenateOp(gates, 1).result, mul(c, f)

    gates, gcx = B.opmath([gh, gc, cx, cy, workspace], body, outs(B, node, 2))
    return gates, gcx, bias_grad(B, gates, has_bias)


@lowers(torch.ops.aten._thnn_fused_gru_cell_backward.default)
def gru_cell_backward(B, node, gh, workspace, has_bias):
    """ATen's CUDA kernel in the opmath type, from `[r, z, n, hx, hn]` in `workspace`."""
    sizes = B.shape(gh)
    acc = opmath(B.dtype(gh))

    def body():
        one, g = B.const(1, acc, sizes), B.v(gh)
        r, z, n, hx, hn = split(B, B.v(workspace), 5, sizes[1])
        a = mul(mul(g, sub(one, z)), sub(one, mul(n, n)))
        reset = mul(mul(mul(a, hn), sub(one, r)), r)
        update = mul(mul(mul(g, sub(hx, n)), sub(one, z)), z)
        gi = shlo.ConcatenateOp([reset, update, a], 1).result
        return gi, shlo.ConcatenateOp([reset, update, mul(a, r)], 1).result, mul(g, z)

    gi, gg, ghx = B.opmath([gh, workspace], body, outs(B, node, 3))
    return gi, gg, ghx, bias_grad(B, gi, has_bias), bias_grad(B, gg, has_bias)


@lowers(
    torch.ops.aten._cudnn_rnn_backward.default, torch.ops.aten.mkldnn_rnn_layer_backward.default
)
def rnn_backward(B, node, *args, **kwargs):
    raise NotImplementedError(
        f'{node.target} is not supported: it reads the buffer that the forward op saved, whose '
        'layout is internal to cuDNN or oneDNN.'
    )
