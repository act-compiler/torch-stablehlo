"""Higher-order ops, each following its dense implementation in `torch._higher_order_ops`.

Branches are lowered to `stablehlo.if` and `stablehlo.case`, and loops and scans to
`stablehlo.while`.
A wrapper op's subgraph is inlined.
Each subgraph is lowered by `graph.call`, which threads the RNG state through it.
"""

from . import associative_scan, branch, inline, loop, scan  # noqa: F401
