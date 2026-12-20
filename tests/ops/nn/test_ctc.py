"""CTC loss backward over padded and concatenated targets, and over an empty batch."""

import pytest
import torch

from tests.harness import DEVICE, F32, Case, cases, randint, randn

# Time steps, batch size, classes, and the longest target
T, N, C, L = 7, 3, 6, 3
STEPS, LENGTHS = [7, 5, 6], [3, 1, 2]


def given(targets, *lengths, longest=L):
    """The loss's gradient, log-probabilities, targets, lengths, losses, and log-alphas."""
    return lambda d: (
        randn(N).to(d),
        randn(T, N, C).log_softmax(-1).to(d),
        targets,
        *(torch.tensor(v) for v in lengths),
        randn(N).abs().to(d),
        randn(N, T, 2 * longest + 1).to(d),
    )


def fixed(lengths):
    op = torch.ops.aten._ctc_loss_backward
    return lambda g, lp, t, nll, a: op(g, lp, t, STEPS, lengths, nll, a, 0, False)


ROWS, FLAT = randint(1, C, N, L), randint(1, C, sum(LENGTHS))
CASES = [
    Case('rows', fixed(LENGTHS), given(ROWS), F32),
    Case('no_targets', fixed([0] * N), given(randint(1, C, 0), longest=0), F32),
    Case(
        'tensor_lengths',
        lambda g, lp, t, i, n, nll, a: torch.ops.aten._ctc_loss_backward(
            g, lp, t, i, n, nll, a, 0, True
        ),
        given(FLAT, STEPS, LENGTHS),
        F32,
    ),
    Case(
        'no_sequences',
        lambda g, lp, t, nll, a: torch.ops.aten._ctc_loss_backward(g, lp, t, [], [], nll, a, 0),
        lambda d: (
            randn(0).to(d),
            randn(T, 0, C).to(d),
            torch.zeros(0, L, dtype=torch.int64),
            randn(0).to(d),
            randn(0, T, 2 * L + 1).to(d),
        ),
        F32,
        pytest.mark.skipif(
            DEVICE == 'cuda',
            reason='torch.export: no fake kernel, and the CUDA kernel rejects an empty batch',
        ),
    ),
]


test_ctc = cases(CASES)
