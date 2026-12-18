# Differences from PyTorch

This page lists what the exported module leaves out, and where its results differ from those of PyTorch's kernels.

## Dead code, asserts, and side effects

`torch_stablehlo.emit` handles these cases.

- **Dead nodes**: only the nodes that the results depend on are emitted.
  - `export` raises `NotImplementedError` for a dead op with a side effect.
- **Runtime asserts**: `_assert_async`, `_assert_scalar`, and the other runtime asserts feed no result, so they are dead and never emitted.
- **Effect ops**: `export` raises `NotImplementedError` for `_print` and every other effect op, live or dead, as for an op without a lowering.
