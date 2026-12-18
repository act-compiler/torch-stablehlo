# Decompositions

This page lists the ops that `torch_stablehlo.decomp` decomposes before lowering, and the ops that each one becomes.

- `decompose` runs `run_decompositions` with `torch.export.default_decompositions()` and the entries below, minus every op in `LOWER`, so each op with a lowering is preserved.
  - `decomp.TORCH_DECOMP_OPS`: the `torch._decomp` entries of these ops, which the default table lacks.
  - `_stack` by `torch._refs.stack`, and `out_dtype` by `out_dtype_dense`.
- An entry also applies to an op that has a `CompositeImplicitAutograd` (CIA) kernel as well as a CPU or CUDA kernel, such as `silu_backward`, which `run_decompositions` would otherwise preserve.
- Every other op is decomposed by PyTorch's own decomposition, in the dtypes that it specifies, such as `mse_loss` in f32 by `pw_cast_for_opmath`.
- Each row below lists the ops that remain after `decompose` in a program that calls the op, leaving out `getitem` and the runtime asserts.
- Where those ops depend on the arguments, a row lists their union over the f32 test programs of the op, as `tests/mlir-hashes-cpu.tsv` records them.
- The default table also holds the in-place, `out=`, and backward overloads of many ops below.

## Contractions

| op            | decomposes to                                                                     |
| ------------- | --------------------------------------------------------------------------------- |
| `linear`      | `addmm`, `t`, `view`                                                              |
| `addmm.dtype` | `add.Tensor`, `mm.dtype`, `mul.Tensor`                                            |
| `matmul`      | `dot`, `mm`, `mv`, `squeeze.dim`, `unsqueeze`                                     |
| `einsum`      | `mul.Tensor`, `permute`, `sum.dim_IntList`, `unsqueeze`                           |
| `tensordot`   | `dot`, `mm`, `mul.Tensor`, `permute`, `squeeze`, `sum`, `sum.dim_IntList`, `view` |
| `outer`       | `mul.Tensor`, `view`                                                              |
| `kron`        | `_unsafe_view`, `mul.Tensor`                                                      |

## Shapes

| op                           | decomposes to                              |
| ---------------------------- | ------------------------------------------ |
| `stack`                      | `cat`, `unsqueeze`, `view`                 |
| `_stack`                     | `cat`, `view`                              |
| `tile`                       | `repeat`                                   |
| `rot90`                      | `flip`, `transpose.int`                    |
| `pixel_shuffle`              | `_unsafe_view`, `clone`, `permute`, `view` |
| `native_channel_shuffle`     | `clone`, `permute`, `view`                 |
| `repeat_interleave.self_int` | `clone`, `expand`, `unsqueeze`, `view`     |

## Activations

| op              | decomposes to                                                                                          |
| --------------- | ------------------------------------------------------------------------------------------------------ |
| `relu6`         | `hardtanh`                                                                                             |
| `celu`          | `expm1`, `gt.Scalar`, `where.self`                                                                     |
| `softshrink`    | `abs`, `gt.Scalar`, `mul.Tensor`, `sign`, `sub.Tensor`, `where.self`                                   |
| `tanhshrink`    | `sub.Tensor`, `tanh`                                                                                   |
| `softsign`      | `abs`, `add.Tensor`, `div.Tensor`                                                                      |
| `prelu`         | `gt.Scalar`, `mul.Tensor`, `view`, `where.self`                                                        |
| `silu`          | `mul.Tensor`, `sigmoid`                                                                                |
| `silu_backward` | `add.Tensor`, `mul.Tensor`, `sigmoid`, `sub.Tensor`                                                    |
| `softplus`      | `div.Tensor`, `exp`, `gt.Scalar`, `log1p`, `mul.Tensor`, `where.self`                                  |
| `mish`          | `exp`, `gt.Scalar`, `log1p`, `mul.Tensor`, `tanh`, `where.self`                                        |
| `mish_backward` | `add.Tensor`, `exp`, `gt.Scalar`, `log1p`, `mul.Tensor`, `sigmoid`, `sub.Tensor`, `tanh`, `where.self` |
| `hardswish`     | `add.Tensor`, `clamp`, `div.Tensor`, `mul.Tensor`                                                      |
| `glu`           | `mul.Tensor`, `sigmoid`, `slice.Tensor`                                                                |

## Losses

| op               | decomposes to                                                                                                  |
| ---------------- | -------------------------------------------------------------------------------------------------------------- |
| `mse_loss`       | `mean`, `pow.Tensor_Scalar`, `sub.Tensor`, `sum`                                                               |
| `l1_loss`        | `abs`, `mean`, `sub.Tensor`, `sum`                                                                             |
| `smooth_l1_loss` | `abs`, `div.Tensor`, `lt.Scalar`, `mean`, `mul.Tensor`, `pow.Tensor_Scalar`, `sub.Tensor`, `sum`, `where.self` |
| `huber_loss`     | `abs`, `lt.Scalar`, `mean`, `mul.Tensor`, `sub.Tensor`, `sum`, `where.self`                                    |

## Elementwise math

| op                                     | decomposes to                                                                                                                                                |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `logaddexp`                            | `abs`, `add.Tensor`, `eq.Tensor`, `exp`, `expand`, `ge.Tensor`, `log1p`, `logical_and`, `logical_not`, `mul.Tensor`, `ne.Scalar`, `sub.Tensor`, `where.self` |
| `special_ndtr`                         | `add.Scalar`, `erf`, `mul.Scalar`                                                                                                                            |
| `clamp_min`, `clamp_max`               | `clamp`                                                                                                                                                      |
| `clamp_min.Tensor`, `clamp_max.Tensor` | `clamp.Tensor`                                                                                                                                               |
| `lerp.Tensor`                          | `abs`, `add.Tensor`, `ge.Scalar`, `mul.Tensor`, `sub.Tensor`, `where.self`                                                                                   |
| `addcmul`                              | `add.Tensor`, `mul.Tensor`                                                                                                                                   |
| `addcdiv`                              | `add.Tensor`, `div.Tensor`, `mul.Tensor`                                                                                                                     |

## Elementwise predicates and aliases

| op                          | decomposes to                                                                                                                                   |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `deg2rad`                   | `mul.Tensor`                                                                                                                                    |
| `isclose`                   | `abs`, `add.Scalar`, `bitwise_and.Tensor`, `bitwise_or.Tensor`, `eq.Tensor`, `le.Tensor`, `mul.Scalar`, `mul.Tensor`, `ne.Scalar`, `sub.Tensor` |
| `isfinite`                  | `abs`, `eq.Tensor`, `mul.Tensor`, `ne.Scalar`                                                                                                   |
| `square`                    | `pow.Tensor_Scalar`                                                                                                                             |
| `rsub.Scalar`               | `sub.Tensor`                                                                                                                                    |
| `float_power.Tensor_Scalar` | `_to_copy`, `pow.Tensor_Scalar`                                                                                                                 |
| `special_erfinv`            | `erfinv`                                                                                                                                        |

## Reductions

| op              | decomposes to                  |
| --------------- | ------------------------------ |
| `count_nonzero` | `ne.Scalar`, `sum.dim_IntList` |
| `aminmax`       | `amax`, `amin`                 |
