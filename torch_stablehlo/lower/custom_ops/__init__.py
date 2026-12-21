"""Decompositions of third-party custom ops, one module per library.

Each entry decomposes a custom op that has no registered decomposition into PyTorch ops.
It is keyed by the op's qualified name, or by `hub:<kernel>::<op>` for a Hugging Face Hub kernel.
"""

import re
from dataclasses import dataclass

import torch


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
from . import flash_attn, hub, sglang, vllm

DECOMPOSITIONS = {
    **flash_attn.DECOMPOSITIONS,
    **vllm.DECOMPOSITIONS,
    **sglang.DECOMPOSITIONS,
    **hub.DECOMPOSITIONS,
}
# A Hub kernel's namespace: `_<kernel>[_<backend>]_<build hash>[_dirty]`
HUB = re.compile(r'_(\w+?)(?:_(?:cuda|rocm|xpu|metal|cpu|npu))?_[0-9a-f]{7,}(?:_dirty)?')


def signature(schema):
    """The name, type, write flag, default flag, and default value of each argument and result."""
    values = (*schema.arguments, *schema.returns)
    return [
        (
            a.name,
            str(a.type),
            bool(a.alias_info and a.alias_info.is_write),
            a.has_default_value(),
            a.default_value,
        )
        for a in values
    ]


def decomposition(op):
    """`op`'s entry in `DECOMPOSITIONS`, or None. Raises if `op`'s schema differs from the
    entry's."""
    # Key by qualified name, else by Hub kernel name.
    key = op.name()
    if key not in DECOMPOSITIONS and (hub := HUB.fullmatch(op.namespace)):
        key = f'hub:{hub[1]}::{key.split("::")[1]}'
    row = DECOMPOSITIONS.get(key)
    if row and signature(op._schema) != signature(torch._C.parse_schema(row.schema)):
        raise NotImplementedError(
            f'{op.name()} with schema {op._schema} is not supported: its custom-op '
            f'decomposition, written for {row.release}, supports only {row.schema}. Register a '
            'decomposition for this schema with torch._decomp.register_decomposition.'
        )
    return row
