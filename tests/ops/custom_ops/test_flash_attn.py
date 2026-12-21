"""Stubs of flash-attn 2's forward ops are exported through their custom-op decompositions, with a
warning."""

import math

import pytest
import torch

from tests.harness import F32, Case, Fn, inputs, run_on_device, xfail

I32 = torch.int32
# (batch, sequence, heads, dim), with more keys than queries
SQ, SKV = (2, 12, 4, 16), (2, 20, 4, 16)
# Varlen: sequences of 5, 0, and 7 queries over 6, 3, and 9 keys
CU_Q, CU_K = torch.tensor([0, 5, 5, 12], dtype=I32), torch.tensor([0, 6, 9, 18], dtype=I32)


def rounded(n):
    return (n + 127) // 128 * 128


# Stubs of flash-attn's custom ops with the upstream signatures, for CUDA only
@torch.library.custom_op('flash_attn::_flash_attn_forward', mutates_args=(), device_types='cuda')
def forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: torch.Tensor | None,
    return_softmax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError('This stub op cannot run: only its fake kernel is implemented.')


@forward.register_fake
def forward_fake(q, k, v, dropout_p, scale, causal, left, right, softcap, alibi, softmax):
    b, sq, h, _ = q.shape
    lse = q.new_empty(b, h, sq, dtype=torch.float32)
    p = q.new_empty(b, h, rounded(sq), rounded(k.shape[1])) if softmax else q.new_empty(0)
    return torch.empty_like(q), lse, p, q.new_empty(2, dtype=torch.int64)


@torch.library.custom_op(
    'flash_attn::_flash_attn_varlen_forward', mutates_args=(), device_types='cuda'
)
def varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    return_softmax: bool = False,
    block_table: torch.Tensor | None = None,
    leftpad_k: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    zero_tensors: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError('This stub op cannot run: only its fake kernel is implemented.')


@varlen_forward.register_fake
def varlen_forward_fake(q, k, v, cq, ck, mq, mk, *args, **kwargs):
    total, h, _ = q.shape
    lse = q.new_empty(h, total, dtype=torch.float32)
    return torch.empty_like(q), lse, q.new_empty(0), q.new_empty(2, dtype=torch.int64)


def flash(q, k, v, causal=False, left=-1, right=-1, softcap=0.0, alibi=None, softmax=False):
    scale = 1 / math.sqrt(q.shape[-1])
    args = 0.0, scale, causal, left, right, softcap, alibi, softmax
    return torch.ops.flash_attn._flash_attn_forward(q, k, v, *args)


def varlen(q, k, v, cq, ck, causal=False, **kw):
    sizes = 7, 9, 0.0, 0.25, causal
    return torch.ops.flash_attn._flash_attn_varlen_forward(q, k, v, cq, ck, *sizes, **kw)


def packed(*extra):
    """Packed q, k, and v in the given dtype, then the cumulative sequence lengths and `extra`."""
    return lambda d: (*inputs((12, 4, 16), (18, 4, 16), (18, 4, 16))(d), CU_Q, CU_K, *extra)


CASES = [
    (
        Case(
            'forward_alibi',
            lambda q, k, v, s: flash(q, k, v, alibi=s),
            lambda d: (*inputs(SQ, SKV, SKV)(d), torch.tensor([0.5, 0.25, 0.125, 0.0625])),
            F32,
        ),
        'flash_attn::_flash_attn_forward: by the custom-op decomposition',
    ),
    (
        Case(
            'forward_softmax',
            lambda *a: flash(*a, softmax=True),
            inputs(SQ, SKV, SKV),
            F32,
            marks=xfail(NotImplementedError, 'flash_attn::_flash_attn_forward return_softmax'),
        ),
        None,
    ),
    (
        Case(
            'forward_softcap',
            lambda *a: flash(*a, softcap=30.0),
            inputs(SQ, SKV, SKV),
            F32,
            marks=xfail(NotImplementedError, 'flash_attn::_flash_attn_forward softcap'),
        ),
        None,
    ),
    (
        Case(
            'varlen_window',
            lambda *a: varlen(*a, window_size_left=3, window_size_right=1),
            packed(),
            F32,
        ),
        'flash_attn::_flash_attn_varlen_forward: by the custom-op decomposition',
    ),
    (
        Case(
            'varlen_leftpad_k',
            lambda q, k, v, cq, ck, p: varlen(q, k, v, cq, ck, leftpad_k=p),
            packed(torch.tensor([1, 0, 2], dtype=I32)),
            F32,
            marks=xfail(NotImplementedError, 'flash_attn::_flash_attn_varlen_forward leftpad_k'),
        ),
        None,
    ),
]


@pytest.mark.parametrize(
    'case,match', [pytest.param(c, m, id=f'{c}-float32', marks=c.marks) for c, m in CASES]
)
def test_flash_attn(case, match):
    # A failing case warns before it raises.
    with pytest.warns(UserWarning, match=match or 'by the custom-op decomposition'):
        run_on_device(Fn(case.fn).eval(), case.inputs(torch.float32))
