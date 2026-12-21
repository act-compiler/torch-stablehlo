"""The lowering table, which maps each op to its lowering function.

A lowering function is `(builder, node, *args, **kwargs) -> value`.
"""

from torch._C import _dispatch_has_kernel
from torch._library.utils import lookup_op

LOWER = {}
# Lowerings, keyed by name, of ops that PyTorch defines only once Dynamo or Inductor is imported
LAZY_LOWERINGS = {}


def lowers(*targets):
    def register(fn):
        for t in targets:
            (LAZY_LOWERINGS if isinstance(t, str) else LOWER)[t] = fn
        return fn

    return register


def resolve_lazy_lowerings():
    """Add to `LOWER` each lowering in `LAZY_LOWERINGS` whose op PyTorch has defined by now."""
    LOWER.update(
        {lookup_op(name): fn for name, fn in LAZY_LOWERINGS.items() if _dispatch_has_kernel(name)}
    )


from . import (  # noqa: F401
    collective,
    custom_ops,
    elementwise,
    fft,
    higher_order,
    index,
    linalg,
    nn,
    quantized,
    random,
    reduce,
    spatial,
    special,
    tensor,
)
