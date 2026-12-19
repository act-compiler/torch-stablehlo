# Decompositions

This page lists the ops that `torch_stablehlo.decomp` decomposes before lowering, and the ops that each one becomes.

- `decompose` runs `run_decompositions` with `torch.export.default_decompositions()` and the entries below, minus every op in `LOWER`, so each op with a lowering is preserved.
  - `decomp.EXTRA_DECOMPOSITIONS`: each op mapped to the ATen op, composite, or kernel that defines it.
  - `decomp.TORCH_DECOMP_OPS`: the `torch._decomp` entries of these ops, which the default table lacks.
  - `_stack` by `torch._refs.stack`, and `out_dtype` by `out_dtype_dense`.
  - `decomp.table`: each functional `_foreach_*` op by its ATen `CompositeExplicitAutograd` kernel, which applies the op to each tensor, and `_foreach_zero` as `zeros_like` of each tensor.
  - `optim.DECOMPOSITIONS` and `optim.INPLACE`: the `_fused_*` optimizer steps and the gradient scaler's ops, as [Optimizer steps](#optimizer-steps) describes.
  - `quantized.DECOMPOSITIONS`: replaces the Python kernels of four `quantized_decomposed` ops, and defines ATen's `quantize_per_tensor` and fake-quantize ops, as [Quantized ops](#quantized-ops) describes.
- **Custom ops**: a custom op, one outside the `aten` and `prims` namespaces, is decomposed by its `CompositeExplicitAutograd` kernel when `torch.library` registered that kernel as a Python function, unless a registered decomposition takes precedence.
  - A `torch.library.custom_op`, or an op with only a C++ kernel, is exported as [Custom ops](custom-ops.md) describes.
  - Otherwise it is preserved, and `export` raises `NotImplementedError` for it as an op without a lowering.
- An entry also applies to an op that has a `CompositeImplicitAutograd` (CIA) kernel as well as a CPU or CUDA kernel, such as `silu_backward`, which `run_decompositions` would otherwise preserve.
- Every other op is decomposed by PyTorch's own decomposition, in the dtypes that it specifies, such as `mse_loss` in f32 by `pw_cast_for_opmath`.
- Each row below lists the ops that remain after `decompose` in a program that calls the op, leaving out `getitem` and the runtime asserts.
- Where those ops depend on the arguments, a row lists their union over the f32 test programs of the op, as `tests/mlir-hashes-amd64.tsv` records them.
- The default table also holds the in-place, `out=`, and backward overloads of many ops below.

## Contractions and convolutions

| op                                  | decomposes to                                                                                    |
| ----------------------------------- | ------------------------------------------------------------------------------------------------ |
| `linear`                            | `addmm`, `t`, `view`                                                                             |
| `addmm.dtype`                       | `add.Tensor`, `mm.dtype`, `mul.Tensor`                                                           |
| `matmul`                            | `dot`, `mm`, `mv`, `squeeze.dim`, `unsqueeze`                                                    |
| `einsum`                            | `mul.Tensor`, `permute`, `sum.dim_IntList`, `unsqueeze`                                          |
| `tensordot`                         | `dot`, `mm`, `mul.Tensor`, `permute`, `squeeze`, `sum`, `sum.dim_IntList`, `view`                |
| `outer`                             | `mul.Tensor`, `view`                                                                             |
| `kron`                              | `_unsafe_view`, `mul.Tensor`                                                                     |
| `linalg_cross`                      | `add.Tensor`, `arange`, `expand`, `index_select`, `mul.Tensor`, `remainder.Scalar`, `sub.Tensor` |
| `trace`                             | `diagonal_copy`, `sum`                                                                           |
| `_addmm_activation`                 | `add.Tensor`, `gelu`, `mm`, `mul.Tensor`                                                         |
| `linalg_matrix_power`               | `_to_copy`, `arange`, `clone`, `copy`, `eq.Tensor`, `mm`, `unsqueeze`                            |
| `conv2d`                            | `convolution`, `squeeze.dim`, `unsqueeze`                                                        |
| `conv_transpose2d.input`            | `convolution`, `squeeze.dim`, `unsqueeze`                                                        |
| `_slow_conv2d_backward.output_mask` | `convolution_backward` with one group and no dilation, by `decomp.EXTRA_DECOMPOSITIONS`          |

## Shapes

| op                           | decomposes to                                                                                                        |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `stack`                      | `cat`, `unsqueeze`, `view`                                                                                           |
| `_stack`                     | `cat`, `view`                                                                                                        |
| `view_copy.dtype`            | `clone`, `view.dtype`                                                                                                |
| `tile`                       | `repeat`                                                                                                             |
| `rot90`                      | `flip`, `transpose.int`                                                                                              |
| `pixel_shuffle`              | `_unsafe_view`, `clone`, `permute`, `view`                                                                           |
| `native_channel_shuffle`     | `clone`, `permute`, `view`                                                                                           |
| `repeat_interleave.self_int` | `clone`, `expand`, `unsqueeze`, `view`                                                                               |
| `tril`                       | `arange`, `le.Scalar`, `scalar_tensor`, `sub.Tensor`, `unsqueeze`, `where.self`                                      |
| `diag_embed`                 | `arange`, `arange.start`, `cat`, `eq.Tensor`, `permute`, `scalar_tensor`, `unsqueeze`, `view`, `where.self`, `zeros` |
| `eye`                        | `_to_copy`, `arange`, `eq.Tensor`, `unsqueeze`                                                                       |
| `block_diag`                 | `cat`, `view`, `zeros`                                                                                               |
| `linalg_vander`              | `cat`, `cumprod`, `expand`, `new_ones`, `unsqueeze`                                                                  |

## Indexing

| op                          | decomposes to                                                                   |
| --------------------------- | ------------------------------------------------------------------------------- |
| `take`                      | `_local_scalar_dense`, `index.Tensor`, `select.int`, `view`                     |
| `take_along_dim`            | `expand`, `gather`, `remainder.Scalar`                                          |
| `index_add`                 | `index_put`, `mul.Tensor`, `squeeze.dim`, `unsqueeze`                           |
| `index_copy`                | `index_put`, `squeeze.dim`, `unsqueeze`                                         |
| `index_fill.int_Scalar`     | `clone`, `expand`, `index_put`, `scalar_tensor`, `squeeze.dim`, `unsqueeze`     |
| `masked_fill.Scalar`        | `scalar_tensor`, `where.self`                                                   |
| `_unsafe_index.Tensor`      | `index.Tensor`                                                                  |
| `one_hot`                   | `_to_copy`, `all`, `arange`, `eq.Tensor`, `ge.Scalar`, `lt.Scalar`, `unsqueeze` |
| `embedding_bag.padding_idx` | `_embedding_bag_forward_only`, `clone`                                          |

## Norms, softmax, and attention

| op                                           | decomposes to                                                                                                                                                                           |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `layer_norm`                                 | `native_layer_norm`                                                                                                                                                                     |
| `group_norm`                                 | `native_group_norm`                                                                                                                                                                     |
| `instance_norm`                              | `_native_batch_norm_legit_functional`, `alias`, `copy`, `mean.dim`, `repeat`, `view`                                                                                                    |
| `softmax.int`                                | `_softmax`                                                                                                                                                                              |
| `log_softmax.int`                            | `_log_softmax`                                                                                                                                                                          |
| `_safe_softmax`                              | `_softmax`, `all.dim`, `eq.Scalar`, `where.self`, `zeros_like`                                                                                                                          |
| `_scaled_dot_product_attention_math`         | `_softmax`, `all.dim`, `bmm`, `eq.Scalar`, `expand`, `mul.Scalar`, `transpose.int`, `view`, `where.self`, `zeros_like`                                                                  |
| `dropout`                                    | `native_dropout`                                                                                                                                                                        |
| `_fused_dropout`                             | `_to_copy`, `div.Tensor`, `lt.Scalar`, `mul.Tensor`, `rand_like`, `scalar_tensor`                                                                                                       |
| `_batch_norm_no_update`                      | `_to_copy`, `add.Tensor`, `empty.memory_format`, `mul.Tensor`, `new_zeros`, `rsqrt`, `sub.Tensor`, `unsqueeze`                                                                          |
| `native_batch_norm`, not training            | `_native_batch_norm_legit_no_training`                                                                                                                                                  |
| `batch_norm_backward`, training              | `mul.Tensor`, `sub.Tensor`, `sum.dim_IntList`, `unsqueeze`                                                                                                                              |
| `_weight_norm_interface_backward`            | ATen's `_weight_norm_differentiable_backward` in f32, each gradient rounded once, by `decomp.EXTRA_DECOMPOSITIONS`: `div.Tensor`, `mul.Tensor`, `sub.Tensor`, `sum.dim_IntList`, `view` |
| `_scaled_dot_product_attention_math_for_mps` | the ops of `_scaled_dot_product_attention_math`, by `decomp.EXTRA_DECOMPOSITIONS`                                                                                                       |

## Activations

| op                                    | decomposes to                                                                                          |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `relu6`                               | `hardtanh`                                                                                             |
| `celu`                                | `expm1`, `gt.Scalar`, `where.self`                                                                     |
| `selu`                                | `elu`                                                                                                  |
| `threshold`                           | `le.Scalar`, `scalar_tensor`, `where.self`                                                             |
| `softshrink`                          | `abs`, `gt.Scalar`, `mul.Tensor`, `sign`, `sub.Tensor`, `where.self`                                   |
| `hardshrink`                          | `abs`, `le.Scalar`, `scalar_tensor`, `where.self`                                                      |
| `log_sigmoid`                         | `abs`, `exp`, `log1p`, `minimum`, `neg`, `new_zeros`, `sub.Tensor`                                     |
| `tanhshrink`                          | `sub.Tensor`, `tanh`                                                                                   |
| `softsign`                            | `abs`, `add.Tensor`, `div.Tensor`                                                                      |
| `prelu`                               | `gt.Scalar`, `mul.Tensor`, `view`, `where.self`                                                        |
| `silu`                                | `mul.Tensor`, `sigmoid`                                                                                |
| `silu_backward`                       | `add.Tensor`, `mul.Tensor`, `sigmoid`, `sub.Tensor`                                                    |
| `softplus`                            | `div.Tensor`, `exp`, `gt.Scalar`, `log1p`, `mul.Tensor`, `where.self`                                  |
| `mish`                                | `exp`, `gt.Scalar`, `log1p`, `mul.Tensor`, `tanh`, `where.self`                                        |
| `mish_backward`                       | `add.Tensor`, `exp`, `gt.Scalar`, `log1p`, `mul.Tensor`, `sigmoid`, `sub.Tensor`, `tanh`, `where.self` |
| `hardswish`                           | `add.Tensor`, `clamp`, `div.Tensor`, `mul.Tensor`                                                      |
| `glu`                                 | `mul.Tensor`, `sigmoid`, `slice.Tensor`                                                                |
| `rrelu_with_noise_backward`, training | `mul.Tensor`                                                                                           |

## Losses and distances

| op                                 | decomposes to                                                                                                                                                                |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cross_entropy_loss`               | `_log_softmax`, `_to_copy`, `div.Scalar`, `div.Tensor`, `gather`, `mul.Tensor`, `ne.Scalar`, `neg`, `scalar_tensor`, `squeeze.dim`, `sum`, `unsqueeze`, `view`, `where.self` |
| `nll_loss_nd`                      | `gather`, `mul.Tensor`, `ne.Scalar`, `neg`, `scalar_tensor`, `squeeze.dim`, `unsqueeze`, `view`, `where.self`                                                                |
| `mse_loss`                         | `mean`, `pow.Tensor_Scalar`, `sub.Tensor`, `sum`                                                                                                                             |
| `l1_loss`                          | `abs`, `mean`, `sub.Tensor`, `sum`                                                                                                                                           |
| `smooth_l1_loss`                   | `abs`, `div.Tensor`, `lt.Scalar`, `mean`, `mul.Tensor`, `pow.Tensor_Scalar`, `sub.Tensor`, `sum`, `where.self`                                                               |
| `huber_loss`                       | `abs`, `lt.Scalar`, `mean`, `mul.Tensor`, `sub.Tensor`, `sum`, `where.self`                                                                                                  |
| `binary_cross_entropy`             | `full`, `log`, `log1p`, `maximum`, `mean`, `mul.Tensor`, `neg`, `sub.Tensor`                                                                                                 |
| `binary_cross_entropy_with_logits` | `abs`, `exp`, `log1p`, `mean`, `minimum`, `mul.Tensor`, `neg`, `new_zeros`, `sub.Tensor`                                                                                     |
| `kl_div`                           | `eq.Scalar`, `exp`, `isnan`, `log`, `mean`, `mul.Tensor`, `scalar_tensor`, `sub.Tensor`, `where.self`                                                                        |
| `cosine_similarity`                | `clamp.Tensor`, `clone`, `div.Tensor`, `linalg_vector_norm`, `mul.Tensor`, `scalar_tensor`, `sum.dim_IntList`                                                                |
| `pairwise_distance`                | `add.Scalar`, `linalg_vector_norm`, `sub.Tensor`                                                                                                                             |
| `cdist`                            | `_cdist_forward`                                                                                                                                                             |

## Elementwise math

| op                                     | decomposes to                                                                                                                                                |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `logit`                                | `div.Tensor`, `gt.Scalar`, `log`, `lt.Scalar`, `scalar_tensor`, `sub.Tensor`, `where.self`                                                                   |
| `logaddexp`                            | `abs`, `add.Tensor`, `eq.Tensor`, `exp`, `expand`, `ge.Tensor`, `log1p`, `logical_and`, `logical_not`, `mul.Tensor`, `ne.Scalar`, `sub.Tensor`, `where.self` |
| `nan_to_num`                           | `eq.Scalar`, `isnan`, `scalar_tensor`, `where.self`                                                                                                          |
| `frac`                                 | `sub.Tensor`, `trunc`                                                                                                                                        |
| `xlogy.Tensor`                         | `eq.Scalar`, `isnan`, `log`, `mul.Tensor`, `scalar_tensor`, `where.self`                                                                                     |
| `sinc`                                 | `div.Tensor`, `eq.Scalar`, `mul.Tensor`, `scalar_tensor`, `sin`, `where.self`                                                                                |
| `special_entr`                         | `eq.Scalar`, `gt.Scalar`, `isnan`, `log`, `mul.Tensor`, `neg`, `scalar_tensor`, `where.self`                                                                 |
| `special_ndtr`                         | `add.Scalar`, `erf`, `mul.Scalar`                                                                                                                            |
| `special_log_ndtr`                     | `div.Tensor`, `erfc`, `log`, `log1p`, `lt.Scalar`, `mul.Tensor`, `neg`, `special_erfcx`, `sub.Tensor`, `where.self`                                          |
| `special_xlog1py`                      | `eq.Scalar`, `isnan`, `log1p`, `mul.Tensor`, `scalar_tensor`, `where.self`                                                                                   |
| `mvlgamma`                             | `add.Tensor`, `arange.start_step`, `lgamma`, `mul.Tensor`, `sum.dim_IntList`, `unsqueeze`                                                                    |
| `clamp_min`, `clamp_max`               | `clamp`                                                                                                                                                      |
| `clamp_min.Tensor`, `clamp_max.Tensor` | `clamp.Tensor`                                                                                                                                               |
| `lerp.Scalar`                          | `abs`, `add.Tensor`, `full`, `ge.Scalar`, `mul.Tensor`, `sub.Tensor`, `where.self`                                                                           |
| `lerp.Tensor`                          | `abs`, `add.Tensor`, `ge.Scalar`, `mul.Tensor`, `sub.Tensor`, `where.self`                                                                                   |
| `addcmul`                              | `add.Tensor`, `mul.Tensor`                                                                                                                                   |
| `addcdiv`                              | `add.Tensor`, `div.Tensor`, `mul.Tensor`                                                                                                                     |

## Elementwise predicates and aliases

| op                          | decomposes to                                                                                                                                   |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `deg2rad`                   | `mul.Tensor`                                                                                                                                    |
| `heaviside`                 | `eq.Scalar`, `expand`, `isnan`, `logical_or`, `lt.Scalar`, `scalar_tensor`, `where.self`                                                        |
| `isclose`                   | `abs`, `add.Scalar`, `bitwise_and.Tensor`, `bitwise_or.Tensor`, `eq.Tensor`, `le.Tensor`, `mul.Scalar`, `mul.Tensor`, `ne.Scalar`, `sub.Tensor` |
| `isfinite`                  | `abs`, `eq.Tensor`, `mul.Tensor`, `ne.Scalar`                                                                                                   |
| `isin.Tensor_Tensor`        | `any.dims`, `eq.Tensor`, `index.Tensor`, `lt.Scalar`, `scalar_tensor`, `searchsorted.Tensor`, `sort`, `view`, `where.self`                      |
| `floor_divide`              | `div.Tensor_mode`                                                                                                                               |
| `square`                    | `pow.Tensor_Scalar`                                                                                                                             |
| `rsub.Scalar`               | `sub.Tensor`                                                                                                                                    |
| `float_power.Tensor_Scalar` | `_to_copy`, `pow.Tensor_Scalar`                                                                                                                 |
| `special_erfinv`            | `erfinv`                                                                                                                                        |
| `zero_`                     | `clone`, `zeros_like`                                                                                                                           |

## Reductions

| op                | decomposes to                                                                                                                                                                                                                                   |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `std.dim`         | `std.correction`                                                                                                                                                                                                                                |
| `nansum`          | `isnan`, `scalar_tensor`, `sum.dim_IntList`, `where.self`                                                                                                                                                                                       |
| `nanmean`         | `detach`, `div.Tensor`, `isnan`, `logical_not`, `ne.Tensor`, `scalar_tensor`, `sum.dim_IntList`, `where.self`                                                                                                                                   |
| `count_nonzero`   | `ne.Scalar`, `sum.dim_IntList`                                                                                                                                                                                                                  |
| `aminmax`         | `amax`, `amin`                                                                                                                                                                                                                                  |
| `quantile.scalar` | `_to_copy`, `abs`, `add.Tensor`, `any.dim`, `ceil`, `expand`, `full_like`, `gather`, `ge.Scalar`, `isnan`, `mul.Scalar`, `mul.Tensor`, `scalar_tensor`, `sort`, `squeeze.dim`, `sub.Tensor`, `transpose.int`, `unsqueeze`, `view`, `where.self` |
| `argsort`         | `sort`                                                                                                                                                                                                                                          |

## Pooling, resampling, and padding

| op                                                                             | decomposes to                                                                                                                                                                                                                                                                         |
| ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `max_pool2d`                                                                   | `max_pool2d_with_indices`                                                                                                                                                                                                                                                             |
| `max_pool1d`                                                                   | `max_pool2d_with_indices`, `squeeze.dim`, `unsqueeze`                                                                                                                                                                                                                                 |
| `avg_pool1d`                                                                   | `avg_pool2d`, `squeeze.dim`, `unsqueeze`                                                                                                                                                                                                                                              |
| `adaptive_avg_pool1d`                                                          | `_adaptive_avg_pool2d`, `squeeze.dim`, `unsqueeze`                                                                                                                                                                                                                                    |
| `upsample_nearest1d.vec`                                                       | `_to_copy`, `add.Tensor`, `arange`, `index.Tensor`, `mul.Tensor`                                                                                                                                                                                                                      |
| `_upsample_nearest_exact2d.vec`                                                | `_to_copy`, `add.Tensor`, `arange`, `index.Tensor`, `mul.Tensor`, `unsqueeze`                                                                                                                                                                                                         |
| `upsample_nearest1d`, `_upsample_nearest_exact1d`                              | as `upsample_nearest1d.vec`                                                                                                                                                                                                                                                           |
| `upsample_nearest3d`, `_upsample_nearest_exact2d`, `_upsample_nearest_exact3d` | as `_upsample_nearest_exact2d.vec`                                                                                                                                                                                                                                                    |
| `upsample_linear1d.vec`                                                        | `_to_copy`, `add.Tensor`, `arange`, `clamp`, `index.Tensor`, `mul.Tensor`, `sub.Tensor`, `view`                                                                                                                                                                                       |
| `upsample_bicubic2d.vec`                                                       | `_to_copy`, `add.Tensor`, `arange`, `cat`, `clamp`, `floor`, `index.Tensor`, `mul.Tensor`, `slice.Tensor`, `squeeze.dim`, `sub.Tensor`, `unsqueeze`, `view`                                                                                                                           |
| `upsample_bicubic2d`                                                           | as `upsample_bicubic2d.vec`, with `view`                                                                                                                                                                                                                                              |
| `upsample_bilinear2d`                                                          | `_to_copy`, `add.Tensor`, `arange`, `clamp`, `index.Tensor`, `mul.Tensor`, `sub.Tensor`, `view`                                                                                                                                                                                       |
| `upsample_trilinear3d.vec`                                                     | `_to_copy`, `add.Tensor`, `arange`, `clamp`, `index.Tensor`, `mul.Tensor`, `sub.Tensor`, `view`                                                                                                                                                                                       |
| `upsample_trilinear3d`                                                         | as `upsample_trilinear3d.vec`                                                                                                                                                                                                                                                         |
| `pad`, mode `reflect`                                                          | `reflection_pad1d`                                                                                                                                                                                                                                                                    |
| `pad`, mode `circular`                                                         | `copy`, `new_empty`, `slice.Tensor`, `slice_scatter`                                                                                                                                                                                                                                  |
| `im2col`                                                                       | `add.Tensor`, `arange.start_step`, `constant_pad_nd`, `index.Tensor`, `permute`, `unsqueeze`, `view`                                                                                                                                                                                  |
| `col2im`                                                                       | `add.Tensor`, `arange.start_step`, `constant_pad_nd`, `index_put`, `new_zeros`, `permute`, `unsqueeze`, `view`                                                                                                                                                                        |
| `affine_grid_generator`, a size of 1                                           | PyTorch's decomposition computed at a size of 3 and narrowed to its middle point, whose coordinate is 0, by `decomp.EXTRA_DECOMPOSITIONS`: `add.Tensor`, `constant_pad_nd`, `linspace`, `mul.Tensor`, `ones`, `slice.Tensor`, `sum.dim_IntList`, `transpose.int`, `unsqueeze`, `view` |
| `cudnn_affine_grid_generator`, `cudnn_affine_grid_generator_backward`          | cuDNN's grid, from -1 to 1 with a size of 1 at -1, and its transpose, by `decomp.EXTRA_DECOMPOSITIONS`: `bmm`, `cat`, `expand`, `linspace`, `ones_like`, `transpose.int`, `unsqueeze`, `view`                                                                                         |

## Linear algebra

| op                                    | decomposes to                                                                                                                                              |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `linalg_norm`                         | `linalg_vector_norm`                                                                                                                                       |
| `linalg_matrix_norm`                  | `amax`, `linalg_vector_norm`                                                                                                                               |
| `linalg_det`                          | `_linalg_det`                                                                                                                                              |
| `linalg_inv`                          | `linalg_inv_ex`                                                                                                                                            |
| `linalg_solve`                        | `_linalg_solve_ex`                                                                                                                                         |
| `linalg_svd`                          | `_linalg_svd`                                                                                                                                              |
| `linalg_eigh`                         | `_linalg_eigh`                                                                                                                                             |
| `linalg_cholesky`                     | `linalg_cholesky_ex`                                                                                                                                       |
| `linalg_matrix_rank.atol_rtol_tensor` | `_linalg_svd`, `empty.memory_format`, `fill.Scalar`, `full`, `gt.Tensor`, `maximum`, `mul.Tensor`, `slice.Tensor`, `sum.dim_IntList`, `unsqueeze`, `zeros` |

## FFT and others

| op                     | decomposes to                                                                                                     |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `fft_fft`              | `_fft_r2c`, `constant_pad_nd`                                                                                     |
| `fft_rfft`             | `_fft_r2c`, `constant_pad_nd`                                                                                     |
| `stft`                 | `_fft_r2c`, `reflection_pad1d`, `squeeze.dim`, `transpose.int`, `unfold`, `unsqueeze`, `view`, `view_as_real`     |
| `bernoulli`            | `_to_copy`, `lt.Tensor`, `rand`                                                                                   |
| `out_dtype`            | its dense definition: the op in the promoted dtype, then `_to_copy`; on CUDA an int8 `mm` into int32 as `_int_mm` |
| `_efficientzerotensor` | `zeros`, by `decomp.EXTRA_DECOMPOSITIONS`                                                                         |

## Optimizer steps

`torch_stablehlo.lower.optim` decomposes ATen's fused optimizer steps and the gradient scaler's ops, following their ATen kernels.

- Each op has a functional and an in-place form, and each fused step also has a `.tensor_lr` overload for a tensor learning rate.
- A step is computed in its parameter's computation dtype, f32 for bf16 and f16, and each result is rounded once.
- When a `grad_scale` is given, `g` is the gradient divided by it, and the unscaled gradient is stored back.
- `maximize` then negates `g`.
- Weight decay adds `weight_decay * p` to `g`, except in `_fused_adamw`.
- A `found_inf` of 1 leaves every tensor unchanged.
- The step count `t` arrives already incremented, as `torch.optim` passes it to the kernel.

| op                                          | definition                 | StableHLO                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------------- | -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `_fused_sgd`                                | ATen kernel `sgd_math`     | `b = momentum * b + (1 - dampening) * g`, `g` on the first step; `p - lr * b`, or `p - lr * (g + momentum * b)` with `nesterov`; `p - lr * g` without momentum                                                                                                                                                                                        |
| `_fused_adam`                               | ATen kernel `adam_math`    | `m = lerp(m, g, 1 - beta1)`, `v = beta2 * v + (1 - beta2) * g * g`, as in `torch.optim.Adam`; `p - lr / (1 - beta1^t) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps)`, with `amsgrad` by the running maximum of `v`; the bias corrections computed from the betas rounded to the computation dtype, in it, or in f64 for an f32 parameter with bf16 states |
| `_fused_adamw`                              | ATen kernel `adam_math`    | as `_fused_adam` of `p - lr * weight_decay * p`                                                                                                                                                                                                                                                                                                       |
| `_fused_adagrad`                            | ATen kernel `adagrad_math` | `s = s + g * g`, `p - lr / (1 + (t - 1) * lr_decay) * g / (sqrt(s) + eps)`, with the rate `lr / (1 + (t - 1) * lr_decay)` computed in f64 and rounded once                                                                                                                                                                                            |
| `_amp_foreach_non_finite_check_and_unscale` | ATen kernel                | in the gradient's computation dtype: each gradient times `inv_scale`, rounded once; `found_inf` set to 1 if a gradient contains an infinity or a NaN, else as given                                                                                                                                                                                   |
| `_amp_update_scale`                         | ATen kernel                | a nonzero `found_inf` gives `scale * backoff_factor` and a count of 0; the `growth_interval`-th step without one gives `scale * growth_factor`, unless that is infinite, and a count of 0; any other step keeps the scale and adds 1 to the count; each product is computed in f64 and rounded to the scale's dtype                                   |

## Quantized ops

`torch_stablehlo.lower.quantized` decomposes the quantization ops.

- The ops in a program quantized with PT2E (PyTorch 2 Export) quantization come from PyTorch's `quantized_decomposed` namespace and torchao's `torchao` namespace.
- A `quantized_decomposed` op is decomposed by its Python `CompositeExplicitAutograd` kernel.
- A `torchao` op is decomposed by its own `CompositeImplicitAutograd` or `CompositeExplicitAutograd` kernel.
- `torch-stablehlo` imports nothing from torchao.
- `choose_qparams.tensor` and `choose_qparams_symmetric.tensor` run `qparams.qparams`, which follows their Python implementations.
  - Their static checks raise at export, as in eager mode.
  - The math of `determine_qparams` then runs without its data-dependent `check_min_max_valid` branch.
  - No `aminmax` result fails that check: a min above the max, or an empty input, never reaches it.
- `quantize_per_tensor.tensor2` and `quantize_per_channel_group` run `quantize.per_tensor` and `quantize.per_channel_group`, which follow their Python implementations without their checks.
  - `.tensor2` leaves out the `_quant_min_max_bounds_check` of its `item()` bounds, the one-element checks of its scale and zero point, and its f32 input check.
  - `quantize_per_channel_group` leaves out its NaN check and its argument checks, which PyTorch's own implementation runs during `torch.export`.
- A `.tensor` overload reads its scale and zero point by `_local_scalar_dense`, as the `item()` call of its Python implementation does.
- ATen's `quantize_per_tensor` and `.tensor_qparams` with a quantized dtype run `qint.per_tensor`: the quantize op of `quantized_decomposed`, then its dequantize op, in the integer dtype and range of the quantized dtype.
  - Ranges: `qint8` [-128, 127], `quint8` [0, 255], `qint32` [-2^31, 2^31 - 1], `quint4x2` [0, 15], `quint2x4` [0, 3].
- `dequantize.self` of the float tensor that `qint.per_tensor` returns is lowered to a `convert` to f32, as ATen's `dequantize` of a float tensor does.
- ATen's fake-quantize ops run `quantized.fake` and `quantized.observed`, which compute the math of ATen's CUDA kernels with PyTorch ops, except where [Numerical and semantic differences](differences.md#gradients-optimizers-and-fake-quantize) names the CPU kernel.
  - In f32, `q = round(x * (1 / scale)) + zero_point`, rounding half to even, and the result is `(clamp(q, quant_min, quant_max) - zero_point) * scale`, rounded once to the input dtype.
  - The mask is `quant_min <= q <= quant_max`, taken before the clamp.
  - A NaN becomes `quant_min` and falls outside the mask.
  - A float zero point of `fake_quantize_per_channel_affine` is added before rounding, not after.
  - An f64 input is multiplied by the f32 `1 / scale` and rounded in f64, and keeps `q` in f64; the result runs in f32, except per channel with an integer zero point, in f64.
- `_fake_quantize_learnable_per_tensor_affine` reads the first scale and zero point.
- Both learnable forwards use `clamp(round(zero_point))`.
- `_fused_moving_avg_obs_fq_helper` runs as its functional form.
  - Both flags are data-dependent, so both branches are computed and one is selected.
  - **Extrema**: where `observer_on` is 1, `running + averaging_const * (current - running)` in the input dtype, or the current extrema where the running ones are infinite.
  - **Scale and zero point**: where `fake_quant_on` is 1, ATen's `ChooseQuantizationParams` of the running extrema, with 0.1 for a scale of 0 or of infinite reciprocal.
  - **Empty running extrema**: resized to the channel count, as the kernel resizes them, so each mutation result has the new size, not its argument's.

| op                                                                                                                 | decomposes to                                                                                                                                                                                                                                                                                                                         |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `quantized_decomposed.quantize_per_tensor`, `.tensor`, `.tensor2`                                                  | `_to_copy`, `add.Tensor`, `clamp`, `mul.Tensor`, `round`; `.tensor` and `.tensor2` also `_local_scalar_dense`                                                                                                                                                                                                                         |
| `quantized_decomposed.dequantize_per_tensor`, `.tensor`, `.tensor2`                                                | `_to_copy`, `mul.Tensor`, `sub.Tensor`; `.tensor` and `.tensor2` also `_local_scalar_dense`                                                                                                                                                                                                                                           |
| `quantized_decomposed.quantize_per_channel`                                                                        | `_to_copy`, `add.Tensor`, `clamp`, `mul.Tensor`, `permute`, `reciprocal`, `round`, `view`                                                                                                                                                                                                                                             |
| `quantized_decomposed.dequantize_per_channel`                                                                      | `_to_copy`, `mul.Tensor`, `permute`, `sub.Tensor`, `view`                                                                                                                                                                                                                                                                             |
| `quantized_decomposed.choose_qparams.tensor`                                                                       | `_to_copy`, `amax`, `amin`, `clamp`, `div.Tensor`, `full`, `maximum`, `minimum`, `round`, `sub.Tensor`, `zeros_like`                                                                                                                                                                                                                  |
| `quantized_decomposed.choose_qparams_symmetric.tensor`                                                             | `_to_copy`, `amax`, `amin`, `div.Tensor`, `full`, `maximum`, `minimum`, `neg`, `zeros_like`                                                                                                                                                                                                                                           |
| `quantized_decomposed.choose_qparams_per_token_asymmetric`                                                         | `_to_copy`, `add.Tensor`, `amax`, `amin`, `clamp`, `div.Tensor`, `gt.Scalar`, `maximum`, `minimum`, `round`, `sub.Tensor`, `where.self`, `zeros_like`                                                                                                                                                                                 |
| `quantized_decomposed.quantize_per_token`                                                                          | `_to_copy`, `add.Tensor`, `clamp`, `mul.Tensor`, `reciprocal`, `round`                                                                                                                                                                                                                                                                |
| `quantized_decomposed.dequantize_per_token`                                                                        | `_to_copy`, `mul.Tensor`, `sub.Tensor`                                                                                                                                                                                                                                                                                                |
| `quantized_decomposed.dequantize_per_channel_group`                                                                | `_to_copy`, `mul.Tensor`, `sub.Tensor`, `view`; `zeros` with no zero points                                                                                                                                                                                                                                                           |
| `quantized_decomposed.quantize_per_channel_group`                                                                  | `_to_copy`, `add.Tensor`, `clamp`, `mul.Tensor`, `reciprocal`, `round`, `view`                                                                                                                                                                                                                                                        |
| `quantized_decomposed.fake_quant_per_channel`                                                                      | `_to_copy`, `add.Tensor`, `clamp`, `mul.Tensor`, `reciprocal`, `round`, `sub.Tensor`, `unsqueeze`                                                                                                                                                                                                                                     |
| `quantized_decomposed.convert_element_type.no_fuse`                                                                | `prims.convert_element_type`                                                                                                                                                                                                                                                                                                          |
| `torchao.quantize_affine`                                                                                          | `_to_copy`, `add.Tensor`, `clamp`, `mul.Tensor`, `reciprocal`, `round`, `view`                                                                                                                                                                                                                                                        |
| `torchao.dequantize_affine`                                                                                        | `_to_copy`, `mul.Tensor`, `sub.Tensor`, `view`                                                                                                                                                                                                                                                                                        |
| `torchao.choose_qparams_affine`                                                                                    | `_to_copy`, `amax`, `amin`, `clamp`, `div.Tensor`, `maximum`, `minimum`, `view`, `zeros_like`; asymmetric also `round`, `sub.Tensor`; symmetric also `full_like`, `neg`                                                                                                                                                               |
| `torchao.choose_scale_float8`                                                                                      | `_to_copy`, `abs`, `amax`, `div.Tensor`, `view`                                                                                                                                                                                                                                                                                       |
| `torchao.quantize_affine_float8_non_decomposed`, `dequantize_affine_float8_non_decomposed`                         | `_to_copy`, `clamp`, `div.Tensor`, `mul.Tensor`                                                                                                                                                                                                                                                                                       |
| `torchao.reference_dqlinear_int4`                                                                                  | `_to_copy`, `add.Tensor`, `amax`, `amin`, `clamp`, `div.Tensor`, `maximum`, `minimum`, `mm`, `mul.Tensor`, `reciprocal`, `round`, `select.int`, `sub.Tensor`, `sum.dim_IntList`, `t`, `view`, `zeros`, `zeros_like`                                                                                                                   |
| `quantize_per_tensor`, `.tensor_qparams` with a quantized dtype                                                    | assumption: its dequantized f32 value, by the ops of `quantized_decomposed.quantize_per_tensor` and `dequantize_per_tensor`                                                                                                                                                                                                           |
| `fake_quantize_per_tensor_affine`, `fake_quantize_per_tensor_affine_cachemask`                                     | `_to_copy`, `add.Tensor`, `clamp`, `full`, `gt.Scalar`, `mul.Tensor`, `reciprocal`, `round`, `scalar_tensor`, `sub.Tensor`, `where.self`; the mask also `bitwise_and.Tensor`, `ge.Scalar`, `le.Scalar`                                                                                                                                |
| `fake_quantize_per_tensor_affine.tensor_qparams`, `_fake_quantize_per_tensor_affine_cachemask_tensor_qparams`      | the ops above with `select.int` and `ne.Scalar` for `full`, the first also `ones`; the mask also `bitwise_or.Tensor`, `eq.Scalar`                                                                                                                                                                                                     |
| `fake_quantize_per_channel_affine`, `fake_quantize_per_channel_affine_cachemask`                                   | the ops of `fake_quantize_per_tensor_affine` with `view` for `full`                                                                                                                                                                                                                                                                   |
| `_fake_quantize_learnable_per_tensor_affine`, `_fake_quantize_learnable_per_channel_affine`                        | `_to_copy`, `add.Tensor`, `clamp`, `gt.Scalar`, `mul.Tensor`, `reciprocal`, `round`, `scalar_tensor`, `sub.Tensor`, `where.self`; `select.int` per tensor, `view` per channel                                                                                                                                                         |
| `fake_quantize_per_tensor_affine_cachemask_backward`, `fake_quantize_per_channel_affine_cachemask_backward`        | `mul.Tensor`                                                                                                                                                                                                                                                                                                                          |
| `fused_moving_avg_obs_fake_quant`, `_fused_moving_avg_obs_fq_helper`, `_fused_moving_avg_obs_fq_helper_functional` | `_to_copy`, `abs`, `add.Tensor`, `amax`, `amin`, `bitwise_or.Tensor`, `clamp`, `div.Tensor`, `eq.Scalar`, `full`, `gt.Scalar`, `isinf`, `lt.Tensor`, `mul.Tensor`, `ne.Scalar`, `reciprocal`, `round`, `scalar_tensor`, `select.int`, `sub.Tensor`, `view`, `where.self`; symmetric also `bitwise_and.Tensor`, `lt.Scalar`, `maximum` |
| `_fused_moving_avg_obs_fq_helper` with empty running extrema                                                       | assumption: scales of 1 and zero points of 0 until `fake_quant_on`, which the kernel leaves unwritten                                                                                                                                                                                                                                 |
