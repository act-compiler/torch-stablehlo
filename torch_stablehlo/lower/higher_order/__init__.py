"""Higher-order ops, each following its dense implementation in `torch._higher_order_ops`.

A wrapper op's subgraph is inlined.
Each subgraph is lowered by `graph.call`, which threads the RNG state through it.
"""

from . import inline  # noqa: F401
