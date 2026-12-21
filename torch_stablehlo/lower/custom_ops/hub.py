"""Ops of Hugging Face Hub kernels: `rotary`'s `apply_rotary` and `activation`'s activations.

Each op is keyed `hub:<kernel>::<op>`, which matches every build of the kernel.
"""

import math

import torch

from . import Decomposition
from .vllm import ACTS, and_mul, and_mul_form

# The release format: a Hub kernel's repository and revision
RELEASE = 'Hub kernels-community/{} {}'


def apply_rotary(x1, x2, cos, sin, out1, out2, conj):
    sin = -sin if conj else sin
    # Compute both before writing: an output may alias an input.
    first, second = x1 * cos - x2 * sin, x1 * sin + x2 * cos
    out1.copy_(first)
    out2.copy_(second)


def gelu_new(x):
    return (
        0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))
    )


def gelu_fast(x):
    return 0.5 * x * (1.0 + torch.tanh(x * 0.7978845608 * (1.0 + 0.044715 * x * x)))


def gelu_quick(x):
    return x * torch.sigmoid(1.702 * x)


def applied(act):
    """An op that writes `act(input)` to `out`."""

    def fn(out, input):
        out.copy_(act(input))

    return fn


# Each activation's function and formula, with transformers' GELU variants
ACTIVATIONS = {
    **ACTS,
    'gelu_new': (
        gelu_new,
        '0.5 * {0} * (1 + aten.tanh(sqrt(2 / pi) * ({0} + 0.044715 * aten.pow({0}, 3))))',
    ),
    'gelu_fast': (
        gelu_fast,
        '0.5 * {0} * (1 + aten.tanh({0} * 0.7978845608 * (1 + 0.044715 * {0} * {0})))',
    ),
    'gelu_quick': (gelu_quick, '{0} * aten.sigmoid(1.702 * {0})'),
}
ACTIVATION = RELEASE.format('activation', '7b55c39')
DECOMPOSITIONS = {
    'hub:rotary::apply_rotary': Decomposition(
        'apply_rotary(Tensor x1, Tensor x2, Tensor cos, Tensor sin, Tensor! out1, '
        'Tensor! out2, bool conj) -> ()',
        RELEASE.format('rotary', '2d962bf'),
        'out1 <- x1 * cos - x2 * sin, out2 <- x1 * sin + x2 * cos, sin negated if conj',
        apply_rotary,
    ),
    **{
        f'hub:activation::{name}_and_mul': Decomposition(
            f'{name}_and_mul(Tensor! out, Tensor input) -> ()',
            ACTIVATION,
            and_mul_form(name, 'out'),
            and_mul(ACTS[name][0]),
        )
        for name in ACTS
    },
    **{
        f'hub:activation::{name}': Decomposition(
            f'{name}(Tensor! out, Tensor input) -> ()',
            ACTIVATION,
            f'out <- {form.format("input")}',
            applied(act),
        )
        for name, (act, form) in ACTIVATIONS.items()
    },
}
