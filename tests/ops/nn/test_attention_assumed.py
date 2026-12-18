"""Fused attention arguments that PyTorch leaves undefined: each is exported with a warning."""

import contextlib

import pytest
import torch

from tests.harness import F32, Case, Fn, inputs, randn, run_on_device, xfail
from tests.ops.nn.test_attention_variants import (
    CU_K,
    CU_Q,
    I32,
    SKV,
    SQ,
    efficient,
    flash,
    tensors,
    varlen,
)

# Each case and its expected warning, or None
CASES = [
    # Causal, with per-sequence, per-head slopes
    (
        Case(
            'flash_alibi_varlen',
            lambda q, k, v, cq, ck, a: flash(q, k, v, cq, ck, 7, 9, True, alibi_slopes=a),
            varlen((12, 4, 16), (18, 4, 16), CU_Q, CU_K, randn(3, 4).abs()),
            F32,
        ),
        'alibi_slopes: ',
    ),
    (
        Case(
            'flash_debug_mask',
            lambda q, k, v: flash(q, k, v, debug=True),
            inputs(SQ, SKV, SKV),
            F32,
        ),
        'return_debug_mask: ',
    ),
    (
        Case(
            'flash_debug_mask_dropout',
            lambda q, k, v: tensors(
                *torch.ops.aten._flash_attention_forward(
                    q, k, v, None, None, 12, 20, 0.5, False, True
                )
            ),
            inputs(SQ, SKV, SKV),
            F32,
        ),
        'return_debug_mask: ',
    ),
    (
        Case(
            'flash_debug_mask_varlen',
            lambda q, k, v, cq, ck: flash(q, k, v, cq, ck, 7, 9, debug=True),
            varlen((12, 4, 16), (18, 4, 16), CU_Q, CU_K),
            F32,
            marks=xfail(
                NotImplementedError, 'return_debug_mask=True and varlen offsets is not supported'
            ),
        ),
        None,
    ),
    # As many keys as the mask declares: no padding
    (
        Case(
            'flash_debug_mask_128_keys',
            lambda q, k, v: flash(q, k, v, mk=128, debug=True),
            inputs(SQ, (2, 128, 4, 16), (2, 128, 4, 16)),
            F32,
        ),
        'return_debug_mask: ',
    ),
    (
        Case(
            'flash_debug_mask_300_keys',
            lambda q, k, v: flash(q, k, v, mk=300, debug=True),
            inputs(SQ, (2, 300, 4, 16), (2, 300, 4, 16)),
            F32,
            marks=xfail(
                NotImplementedError,
                'return_debug_mask=True over 300 keys is not supported',
            ),
        ),
        None,
    ),
    (
        Case(
            'efficient_seqlen_k',
            lambda q, k, v, n: efficient(q, k, v, seqlen_k=n),
            varlen(SQ, SKV, torch.tensor([20, 13], dtype=I32)),
            F32,
        ),
        'seqlen_k: ignored',
    ),
    (
        Case(
            'efficient_varlen_seqlen_k',
            lambda q, k, v, cq, ck, n: efficient(q, k, v, cq, ck, 7, 9, 2, seqlen_k=n),
            varlen((1, 12, 4, 16), (1, 18, 4, 16), CU_Q, CU_K, torch.tensor([5, 2, 9], dtype=I32)),
            F32,
        ),
        'seqlen_k: read as seqused_k',
    ),
    (
        Case(
            'efficient_window_no_causal',
            lambda q, k, v: efficient(q, k, v, window_size=4),
            inputs(SQ, SKV, SKV),
            F32,
        ),
        'window_size: ',
    ),
]


@pytest.mark.parametrize(
    'case,match', [pytest.param(c, m, id=f'{c}-float32', marks=c.marks) for c, m in CASES]
)
def test_attention_assumed(case, match):
    # A None match leaves the warnings unchecked.
    with pytest.warns(UserWarning, match=match) if match else contextlib.nullcontext():
        run_on_device(Fn(case.fn).eval(), case.inputs(torch.float32))
