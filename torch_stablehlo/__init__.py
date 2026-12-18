"""Export a `torch.export.ExportedProgram` as StableHLO MLIR text.

`export` decomposes the program to Core ATen, preserving each op that has a lowering, and emits
the result as one `@main` function.
"""

from dataclasses import dataclass

import torch

from . import decomp, emit
from .emit import Arg

__all__ = ['Arg', 'Exported', 'export']


@dataclass(frozen=True)
class Exported:
    """An exported program: its StableHLO text, and the arguments and results of `@main`."""

    text: str
    args: tuple[Arg, ...]
    results: tuple[Arg, ...]


def export(ep: torch.export.ExportedProgram) -> Exported:
    """Export `ep` as StableHLO.

    Raises a `NotImplementedError` that lists every op without a lowering, before anything is
    emitted.
    """
    text, args, results = emit.emit(decomp.decompose(ep))
    return Exported(text, tuple(args), tuple(results))
