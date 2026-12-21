"""A Triton kernel adding two vectors, imported only by the cases that launch it."""

import triton
import triton.language as tl


@triton.jit
def add(x, y, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    kept = i < n
    tl.store(out + i, tl.load(x + i, mask=kept) + tl.load(y + i, mask=kept), mask=kept)
