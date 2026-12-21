"""Decompositions of third-party custom ops, one module per library.

Each entry decomposes a custom op that has no registered decomposition into PyTorch ops.
It is keyed by the op's qualified name.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Decomposition:
    """A custom op's decomposition `fn` for `schema`, as of upstream `release`.

    `form` is its formula, shown in the warning.
    """

    schema: str
    release: str
    form: str
    fn: object


# Imported after `Decomposition`, which each module uses
from . import sglang, vllm

DECOMPOSITIONS = {
    **vllm.DECOMPOSITIONS,
    **sglang.DECOMPOSITIONS,
}


def decomposition(op):
    """`op`'s entry in `DECOMPOSITIONS`, or None."""
    return DECOMPOSITIONS.get(op.name())
