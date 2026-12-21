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
- The rows below list each case that StableHLO cannot express, each case where the kernels disagree, and each case where both kernels depart from the definition.
  - The `followed` column names the kernel or definition that the module follows, and why.

### StableHLO spec

| case                        | PyTorch                           | exported module                                                                                                                                                                    |
| --------------------------- | --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| out-of-bounds gather index  | raises at run time                | start index clamped into bounds (spec `gather`)                                                                                                                                    |
| out-of-bounds scatter index | raises at run time                | update skipped (spec `scatter`); for `select_scatter` with a run-time index and `slice_scatter` with a run-time start, the start clamped into bounds (spec `dynamic_update_slice`) |
| integer division by zero    | the CPU kernel raises at run time | implementation-defined value (spec `divide`, `remainder`)                                                                                                                          |

### Values and orders

| case                                                                    | PyTorch kernels                                                                                                                                        | exported module                                    | followed                                                                                                                                                   |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sort(stable=False)`, `topk`, `kthvalue`, `median` ties                 | orders that PyTorch documents as unspecified: the CPU kernel's `std::sort`, and on CUDA an order that depends on the size                              | a stable sort: equal values keep their input order | neither kernel                                                                                                                                             |
| `logcumsumexp`                                                          | the CPU kernel keeps the running value in f64 for f32, complex128 for complex64, and f32 for bf16 and f16; the CUDA kernel keeps it in the input dtype | the running value in the opmath type, rounded once | CUDA for f32 and complex64: it adds no upcast; for bf16 and f16, the CPU kernel's f32, since the module's scan does not combine in the CUDA kernel's order |
| complex `logcumsumexp` whose first element has a `-inf` real part       | the CPU kernel gives `-inf + 0j`, the scan's initial value, and the CUDA kernel keeps the element's imaginary part                                     | `-inf + 0j`                                        | CPU: the exponential is 0 at either imaginary part, so the module keeps the scan's initial value                                                           |
| `_embedding_bag` with `mode='sum'`, `bag_size`                          | the CPU kernel writes it only when the weight requires a gradient, and the CUDA kernel always                                                          | the bag sizes                                      | CUDA: the kernels differ in their math                                                                                                                     |
| `_embedding_bag` with `mode='max'`, `max_indices` of an empty bag       | 0 from the CPU kernel, and -1 from the CUDA kernel                                                                                                     | -1                                                 | CUDA: the kernels differ in their math                                                                                                                     |
| `pow.Tensor_Scalar` in f16 with exponent -0.5, an input of -0 or `-inf` | the CPU kernel calls `std::pow`, which gives `+inf` and 0, and the CUDA kernel calls `rsqrt`, which gives `-inf` and NaN                               | `power`, which gives `+inf` and 0                  | `torch._refs`: the definition                                                                                                                              |
| `linspace` in f16                                                       | both kernels compute the step in f16; the CPU kernel rounds each point once, and the CUDA kernel also rounds `step * i` to f16                         | each point in f32, rounded once                    | `torch._refs`: the definition                                                                                                                              |

### Where both kernels depart from the definition

| case                                                                                  | PyTorch kernels                                                                                                     | exported module                                                                       | followed                        |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------- |
| `max_pool2d_with_indices`, `max_pool3d_with_indices`, a window with several NaNs      | both kernels give the index of the last NaN                                                                         | the index of the first NaN                                                            | `torch._decomp`: the definition |
| `var_mean`, `std_mean`, the mean of a row that holds an infinity                      | NaN from both kernels                                                                                               | `sum / n`, which is `+-inf` unless the row holds infinities of both signs             | `torch._refs`: the definition   |
| `pow.Tensor_Scalar` in bf16, f32, or f64 with exponent -0.5, an input of -0 or `-inf` | both kernels call `rsqrt`, which gives `-inf` and NaN                                                               | `power`, which gives `+inf` and 0                                                     | `torch._refs`: the definition   |
| `linspace` with an integer dtype and non-integer ends                                 | both kernels truncate the ends to integers, then step between them                                                  | each point stepped between the ends as given, then truncated                          | `torch._refs`: the definition   |
| `linspace` in bf16                                                                    | both kernels compute the step and each point in bf16                                                                | each point in f32, rounded once                                                       | `torch._refs`: the definition   |
| `softshrink`, a negative input or -0 with `abs(x) <= lambd`                           | +0 from both kernels                                                                                                | -0, from `x * 0`                                                                      | `torch._refs`: the definition   |
| `var`, `std`, `var_mean`, `std_mean` of `[1e30] * 3` in f32                           | 0 from the CUDA kernel; from the CPU kernel, 0 for `var_mean` and `std_mean`, `inf` for `var`, and 9.3e22 for `std` | `inf`: `mean = sum(x) / n` is about 7.6e22 from `x`, and `(x - mean)^2` overflows f32 | `torch._refs`: the definition   |

### Attention

| case                                                                                                     | PyTorch kernels                                                                                                                                                              | exported module                  | followed                                            |
| -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- | --------------------------------------------------- |
| flash and cuDNN attention with a negative `scale`                                                        | NaN from `_scaled_dot_product_flash_attention` and its backward, and from cuDNN's backward, in rows that depend on padded keys and on the key tile size, which varies by GPU | the SDPA math with that scale    | the SDPA math: the kernels' rows depend on the GPU  |
| `_efficient_attention_forward` with varlen offsets, the logsumexp rows past each length rounded up to 32 | unwritten by the CUDA kernel                                                                                                                                                 | `+inf`                           | the CUDA kernel's value for the written padded rows |
| `_efficient_attention_forward` with `custom_mask_type` 2 and more queries than keys                      | the CUDA kernel's masking depends on its query block size `kQueriesPerBlock`                                                                                                 | bottom-right, `j <= i + Sk - Sq` | the documented bottom-right mask                    |

### Gradients

- `gy`: the gradient of the op's output.

| case                                                                       | PyTorch kernels                                                                                                                                                                         | exported module       | followed                                                                                                   |
| -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- | ---------------------------------------------------------------------------------------------------------- |
| `_embedding_bag_backward` max, a `max_indices` entry at `padding_idx`      | the CUDA kernel skips it, and the CPU kernel adds its gradient                                                                                                                          | skipped               | CUDA: the kernels differ in their math                                                                     |
| `_cdist_backward`, `_pdist_backward` with `p` 1 or `inf`, a NaN difference | the CUDA kernel takes its sign as 0, and the CPU kernel gives NaN                                                                                                                       | 0                     | CUDA: the kernels differ in their math                                                                     |
| `hardshrink_backward`, `softshrink_backward` with a NaN input              | the CUDA kernel and the scalar loop of the CPU kernel give `gy`, and the vector loop of the CPU kernel gives 0                                                                          | `gy`                  | CUDA: the kernels differ in their math                                                                     |
| `_masked_softmax_backward`, an infinite or NaN `gy` at a dropped entry     | the CPU kernel and the CUDA kernel's path for short rows leave the entry out; the CUDA path for rows over 1024 entries or 4096 bytes, or an inner `dim`, sums `gy * 0`, which gives NaN | the entry left out    | the CPU kernel and the CUDA kernel's path for short rows: the CUDA kernel picks its path by the row's size |
| `_masked_softmax_backward` precision                                       | the CPU kernel sums in f64 for f32; the CUDA kernel sums in f32, after rounding `gy * y` to the input dtype                                                                             | as in the CUDA kernel | CUDA: it adds no upcast                                                                                    |

### Matrix multiplication

| case                                               | PyTorch kernels                                                                                                                     | exported module                     | followed                                           |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------- | -------------------------------------------------- |
| `_scaled_mm` with an fp8 result and `scale_result` | the CPU kernel divides the result by `scale_result`, the CUDA kernel multiplies it by `scale_result`, and the XPU kernel ignores it | the result times `1 / scale_result` | CPU: the definition, `_scaled_mm_out_cpu_emulated` |
