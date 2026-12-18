# Differences from PyTorch

This page lists what the exported module leaves out, and where its results differ from those of PyTorch's kernels.

## Dead code, asserts, and side effects

`torch_stablehlo.emit` handles these cases.

- **Dead nodes**: only the nodes that the results depend on are emitted.
  - `export` raises `NotImplementedError` for a dead op with a side effect.
- **Runtime asserts**: `_assert_async`, `_assert_scalar`, and the other runtime asserts feed no result, so they are dead and never emitted.
- **Effect ops**: `export` raises `NotImplementedError` for `_print` and every other effect op, live or dead, as for an op without a lowering.

## Numerical and semantic differences

- Where the CPU and CUDA kernels disagree and neither `torch._refs` nor `torch._decomp` defines the op, the module follows the kernel that computes in the program's own dtypes, adding no upcast. If both kernels upcast, it upcasts as they do, and if they differ in another way, it follows the CUDA kernel.
- Every other op follows its definition: `torch._refs`, else `torch._decomp`, else the ATen composite, else ATen's kernel.
- The rows below list each case that StableHLO cannot express, and each case where the kernels disagree.
  - The `followed` column names the kernel or definition that the module follows, and why.

### StableHLO spec

| case                     | PyTorch                           | exported module                                           |
| ------------------------ | --------------------------------- | --------------------------------------------------------- |
| integer division by zero | the CPU kernel raises at run time | implementation-defined value (spec `divide`, `remainder`) |

### Values and orders

| case                                                                    | PyTorch kernels                                                                                                          | exported module | followed                      |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | --------------- | ----------------------------- |
| `pow.Tensor_Scalar` in f16 with exponent -0.5, an input of -0 or `-inf` | the CPU kernel calls `std::pow`, which gives `+inf` and 0, and the CUDA kernel calls `rsqrt`, which gives `-inf` and NaN | `rsqrt`         | `torch._refs`: the definition |
