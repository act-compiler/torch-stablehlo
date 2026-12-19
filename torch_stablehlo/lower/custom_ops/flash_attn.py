"""flash-attn 2's forward ops, decomposed to `aten._flash_attention_forward`.

A negative window size means no window, and `rng_state` is ATen's RNG state viewed as int64.
`zero_tensors` does not affect the result.
Export raises `NotImplementedError` for a nonzero `softcap`, `return_softmax=True`, or a
`leftpad_k` tensor.
"""

import torch

from . import Decomposition

RELEASE = 'flash-attn v2.8.3.post2'
FORWARD = 'flash_attn::_flash_attn_forward'
VARLEN = 'flash_attn::_flash_attn_varlen_forward'


def reject_unsupported(name, softcap, return_softmax):
    """Raise for an argument of flash-attn op `name` that the ATen op does not support."""
    if softcap != 0:
        raise NotImplementedError(
            f'{name} with softcap={softcap} is not supported: '
            'aten._flash_attention_forward does not support softcapping of the attention scores.'
        )
    if return_softmax:
        raise NotImplementedError(
            f'{name} with return_softmax=True is not supported: flash-attn returns the attention '
            'probabilities in an internal layout, for testing only. Pass return_softmax=False.'
        )


def attend(q, k, v, lengths, dropout_p, scale, causal, window, alibi, **kwargs):
    """flash-attn's `(out, softmax_lse, S_dmask, rng_state)`, computed by the ATen op."""
    # `lengths`: the cumulative sequence lengths or None, then the maximum lengths
    left, right = (None if w < 0 else w for w in window)
    kwargs.update(window_size_left=left, window_size_right=right, alibi_slopes=alibi)
    attention = torch.ops.aten._flash_attention_forward
    out, lse, state, _, mask = attention(
        q, k, v, *lengths, dropout_p, causal, False, scale=scale, **kwargs
    )
    return out, lse, mask, state.view(torch.int64)


def forward(
    q,
    k,
    v,
    dropout_p,
    softmax_scale,
    causal,
    window_size_left,
    window_size_right,
    softcap,
    alibi_slopes,
    return_softmax,
):
    reject_unsupported(FORWARD, softcap, return_softmax)
    lengths = None, None, q.shape[1], k.shape[1]
    window = window_size_left, window_size_right
    return attend(q, k, v, lengths, dropout_p, softmax_scale, causal, window, alibi_slopes)


def varlen_forward(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p,
    softmax_scale,
    causal,
    window_size_left=-1,
    window_size_right=-1,
    softcap=0.0,
    alibi_slopes=None,
    return_softmax=False,
    block_table=None,
    leftpad_k=None,
    seqused_k=None,
    zero_tensors=False,
):
    reject_unsupported(VARLEN, softcap, return_softmax)
    if leftpad_k is not None:
        raise NotImplementedError(
            f'{VARLEN} with leftpad_k is not supported: aten._flash_attention_forward '
            'does not pad keys on the left.'
        )
    lengths = cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
    window = window_size_left, window_size_right
    paged = {'block_table': block_table, 'seqused_k': seqused_k}
    args = dropout_p, softmax_scale, causal, window, alibi_slopes
    return attend(q, k, v, lengths, *args, **paged)


# The arguments that both schemas share
SHARED = 'float dropout_p, float softmax_scale, bool causal'
RESULTS = '(Tensor, Tensor, Tensor, Tensor)'
FORM = (
    'aten._flash_attention_forward({}, dropout_p, causal, False, scale=softmax_scale, '
    'window_size_left=window_size_left, window_size_right=window_size_right, '
    'alibi_slopes=alibi_slopes{}), with a negative window size passed as None'
)
DECOMPOSITIONS = {
    FORWARD: Decomposition(
        f'{FORWARD}(Tensor q, Tensor k, Tensor v, {SHARED}, SymInt window_size_left, '
        'SymInt window_size_right, float softcap, Tensor? alibi_slopes, bool return_softmax) '
        f'-> {RESULTS}',
        RELEASE,
        FORM.format('q, k, v, None, None, q.size(1), k.size(1)', ''),
        forward,
    ),
    VARLEN: Decomposition(
        f'{VARLEN}(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, Tensor cu_seqlens_k, '
        f'SymInt max_seqlen_q, SymInt max_seqlen_k, {SHARED}, SymInt window_size_left=-1, '
        'SymInt window_size_right=-1, float softcap=0., Tensor? alibi_slopes=None, '
        'bool return_softmax=False, Tensor? block_table=None, Tensor? leftpad_k=None, '
        f'Tensor? seqused_k=None, bool zero_tensors=False) -> {RESULTS}',
        RELEASE,
        FORM.format(
            'q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k',
            ', block_table=block_table, seqused_k=seqused_k',
        ),
        varlen_forward,
    ),
}
