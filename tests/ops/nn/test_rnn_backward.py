"""Backward ops of the fused LSTM and GRU cells, and of cuDNN and oneDNN RNN layers."""

import pytest
import torch
from torch.export import Dim

from tests.harness import DEVICE, F32, Case, Fn, cases, inputs, randn, run_on_device, xfail

# Batch and hidden size
N, H = 3, 5
R = Dim('r', min=2)


def lstm(gh, gc, cx, cy, gates):
    """The fused LSTM cell's gradients, including the bias gradient."""
    op = torch.ops.aten._thnn_fused_lstm_cell_backward_impl
    return [g for g in op(gh, gc, cx, cy, gates, True) if g is not None]


def cudnn():
    """The backward op of a one-layer cuDNN LSTM requesting every gradient, and its arguments."""
    h = randn(1, N, H).to(DEVICE)
    weights = [randn(4 * H, n).to(DEVICE) for n in (4, H)] + [randn(4 * H).to(DEVICE)] * 2
    layer = (2, H, 0, 1, False, 0.0, True, False, [], None)
    x = randn(6, N, 4).to(DEVICE)
    y, _, _, reserve, buf = torch.ops.aten._cudnn_rnn(x, weights, 4, None, h, h, *layer)

    def fn(x, h, y, reserve, buf, *weights):
        args = (list(weights), 4, buf, h, h, y, y, h, h, *layer, reserve, [True] * 4)
        return torch.ops.aten._cudnn_rnn_backward(x, *args)

    return fn, (x, h, y, reserve, buf, *weights)


def mkldnn():
    """The backward op of a one-layer oneDNN LSTM, and its arguments."""

    def fn(x, w, b, h, y, buf):
        layer = (False, 2, H, 1, True, True, False, [], False)
        args = (w, w, b, b, h, h, y, h, h, y, h, h, *layer, buf)
        return torch.ops.aten.mkldnn_rnn_layer_backward(x, *args)

    sizes = ((6, N, 4), (4 * H, 4), (4 * H,), (N, H), (6, N, H))
    return fn, (*(randn(*s) for s in sizes), torch.zeros(64, dtype=torch.uint8))


CASES = [
    Case(
        'lstm_cell_one_gradient',
        lambda gh, cx, cy, gates: lstm(gh, None, cx, cy, gates),
        inputs((N, H), (N, H), (N, H), (N, 4 * H)),
        F32,
    ),
    Case(
        'lstm_cell_dynamic',
        lstm,
        inputs((N, H), (N, H), (N, H), (N, H), (N, 4 * H)),
        F32,
        shapes=({0: R},) * 5,
    ),
    # The GRU cell's backward op has no CPU kernel.
    Case(
        'gru_cell_no_bias',
        lambda gh, gates: [
            g
            for g in torch.ops.aten._thnn_fused_gru_cell_backward(gh, gates, False)
            if g is not None
        ],
        inputs((N, H), (N, 5 * H)),
        F32,
        ()
        if DEVICE == 'cuda'
        else xfail(
            NotImplementedError, 'torch.export: no CPU _thnn_fused_gru_cell_backward kernel'
        ),
    ),
]


test_rnn_backward = cases(CASES)


def test_unsupported():
    """The RNN layers' backward ops, which read a buffer internal to cuDNN or oneDNN."""
    fn, args = cudnn() if DEVICE == 'cuda' else mkldnn()
    with pytest.raises(
        NotImplementedError, match='rnn.*backward.default is not supported: it reads the buffer'
    ):
        run_on_device(Fn(fn).eval(), args)
