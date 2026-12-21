"""The lowering table, which maps each op to its lowering function.

A lowering function is `(builder, node, *args, **kwargs) -> value`.
"""

LOWER = {}


def lowers(*targets):
    def register(fn):
        for t in targets:
            LOWER[t] = fn
        return fn

    return register


from . import (  # noqa: F401
    custom_ops,
    elementwise,
    fft,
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
