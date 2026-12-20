"""Fused LSTM and GRU cells, and packing padded sequences."""

import torch

from tests.harness import DEVICE, F32, Case, cases, inputs, randn, xfail

# Batch and hidden size
N, H = 3, 5

CASES = [
    Case(
        'lstm_cell',
        lambda i, h, c, bi, bh: torch.ops.aten._thnn_fused_lstm_cell(i, h, c, bi, bh),
        inputs((N, 4 * H), (N, 4 * H), (N, H), (4 * H,), (4 * H,)),
        F32,
    ),
    Case(
        'lstm_cell_no_bias',
        lambda i, h, c: torch.ops.aten._thnn_fused_lstm_cell(i, h, c),
        inputs((N, 4 * H), (N, 4 * H), (N, H)),
        F32,
        xfail(AttributeError, "torch.export: the meta kernel reads a None bias's device"),
    ),
    Case(
        'gru_cell',
        lambda i, h, x, bi, bh: torch.ops.aten._thnn_fused_gru_cell(i, h, x, bi, bh),
        inputs((N, 3 * H), (N, 3 * H), (N, H), (3 * H,), (3 * H,)),
        F32,
        marks=()
        if DEVICE == 'cuda'
        else xfail(NotImplementedError, 'torch.export: no CPU _thnn_fused_gru_cell kernel'),
    ),
    # Padded steps [time, batch, 2] and their lengths, longest first
    Case(
        'pack_padded_sequence',
        lambda x, n: torch.ops.aten._pack_padded_sequence(x, n, False),
        lambda d: (randn(6, 3, 2).to(d), torch.tensor([6, 4, 1])),
        F32,
        xfail(
            NotImplementedError,
            'PyTorch: the fake kernel declares sizes and dtypes that the real kernel does not return',
        ),
    ),
]


test_rnn = cases(CASES)
