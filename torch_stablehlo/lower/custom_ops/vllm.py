"""vLLM's `_C` ops: RMSNorm, gated activations, and rotary embedding.

Each mutating op's decomposition computes every output before writing any, as an output may
alias an input.
"""

import functools

import torch

from . import Decomposition

RELEASE = 'vLLM v0.35.0'


def norm(name, result, input, weight, epsilon):
    """Write `aten.rms_norm` of `input` into `result`. Raise for a weight of more than one dim."""
    if weight is not None and weight.dim() > 1:
        raise NotImplementedError(
            f'{name} with a {weight.dim()}-D weight is not supported: aten.rms_norm over the '
            'last dim takes a 1-D weight.'
        )
    result.copy_(torch.rms_norm(input, [input.shape[-1]], weight, epsilon))


def rms_norm(result, input, weight, epsilon):
    norm('_C::rms_norm', result, input, weight, epsilon)


def fused_add_rms_norm(input, residual, weight, epsilon):
    total = input + residual
    normed = torch.rms_norm(total, [total.shape[-1]], weight, epsilon)
    residual.copy_(total)
    input.copy_(normed)


def and_mul(act):
    """An op that writes `act` of the last dim's first half, times its second half, to `out`."""

    def fn(out, input):
        d = input.shape[-1] // 2
        out.copy_(act(input[..., :d]) * input[..., d:])

    return fn


# Each gated activation's function and formula, by name
ACTS = {
    'silu': (torch.nn.functional.silu, 'aten.silu({})'),
    'gelu': (torch.nn.functional.gelu, 'aten.gelu({})'),
    'gelu_tanh': (
        functools.partial(torch.nn.functional.gelu, approximate='tanh'),
        "aten.gelu({}, approximate='tanh')",
    ),
}


def and_mul_form(name, out):
    """The formula of gated activation `name` with output `out`."""
    act = ACTS[name][1].format('input[..., :d]')
    return f'{out} <- {act} * input[..., d:] with d = input.size(-1) // 2'


def rotary_embedding(
    positions, query, key, head_size, cos_sin_cache, is_neox, rope_dim_offset=0, inverse=False
):
    # Each position's cache row is cos, then sin.
    cos, sin = cos_sin_cache[positions].chunk(2, -1)
    sin = -sin if inverse else sin
    offset, updates = rope_dim_offset, []
    for x in (query, key):
        if x is None:
            continue
        # Rotate from `offset`: the halves if `is_neox`, else the even and odd elements.
        heads = x.reshape(*positions.shape, -1, head_size)
        half = cos.shape[-1]
        span = heads[..., offset : offset + 2 * half]
        a, b = (
            (span[..., :half], span[..., half:]) if is_neox else (span[..., ::2], span[..., 1::2])
        )
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
        ra, rb = a * c - b * s, b * c + a * s
        rotated = torch.cat([ra, rb], -1) if is_neox else torch.stack([ra, rb], -1).flatten(-2)
        parts = [heads[..., :offset], rotated, heads[..., offset + 2 * half :]]
        updates.append((x, torch.cat(parts, -1).reshape(x.shape)))
    for x, rotated in updates:
        x.copy_(rotated)


# RMSNorm's formula, by the name of its epsilon argument
RMS = 'aten.rms_norm(x, [x.size(-1)], weight, {})'
# Rotary embedding's formula, by its first rotated element and a trailing note
ROTARY = (
    'each query and key head rotated from element {} on by cos_sin_cache[positions], '
    'cos then sin{}: x * cos - y * sin, y * cos + x * sin, with x and y the halves if is_neox, '
    'else the even and odd elements'
)
DECOMPOSITIONS = {
    '_C::rms_norm': Decomposition(
        '_C::rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()',
        RELEASE,
        f'result <- {RMS.format("epsilon")} with x = input',
        rms_norm,
    ),
    '_C::fused_add_rms_norm': Decomposition(
        '_C::fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, '
        'float epsilon) -> ()',
        RELEASE,
        f'x = input + residual, residual <- x, input <- {RMS.format("epsilon")}',
        fused_add_rms_norm,
    ),
    **{
        f'_C::{name}_and_mul': Decomposition(
            f'_C::{name}_and_mul(Tensor! {out}, Tensor input) -> ()',
            RELEASE,
            and_mul_form(name, out),
            and_mul(ACTS[name][0]),
        )
        for name, out in (('silu', 'result'), ('gelu', 'out'), ('gelu_tanh', 'out'))
    },
    '_C::rotary_embedding': Decomposition(
        '_C::rotary_embedding(Tensor positions, Tensor! query, Tensor!? key, int head_size, '
        'Tensor cos_sin_cache, bool is_neox, int rope_dim_offset=0, bool inverse=False) -> ()',
        RELEASE,
        ROTARY.format('rope_dim_offset', ', sin negated if inverse'),
        rotary_embedding,
    ),
}
