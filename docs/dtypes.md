# Dtypes

This page describes the dtypes in which the exported ops compute, and how `torch-stablehlo` stores the dtypes that StableHLO lacks.

## Computation dtypes

- **Default**: an op whose row in [Lowerings](lowerings.md) has no precision note is computed in its result dtype.
- **In f32**: where a row says "in f32", bf16 and f16 operands are converted to f32 once, the formula runs in f32, and each result is converted back once.
  - An f32 or f64 operand is not converted, so the formula runs in its own dtype.
  - f32 is PyTorch's opmath type for bf16 and f16, and the computation dtype that `torch._refs` uses for them.
- **Python scalars**: a binary op with a Python scalar operand, or with an `alpha` other than 1, is computed in f32 as above, but `copysign` stays in the result dtype.
- **Mixed dtypes**: a binary op or comparison of tensors of two dtypes is computed in the opmath type of the promoted dtype, as in `torch._refs`.
- **Reductions**: a sum or product of bf16 or f16 accumulates in f32 and is converted back once.
  - A max or min is computed in the input dtype.
  - With `dtype=`, the input is converted directly to the result's computation dtype, and the result is rounded once.
- **Contractions**: a `dot_general` of bf16, f16, or f32 operands accumulates in f32, as its `algorithm` attribute specifies.
  - A `convolution` converts bf16 and f16 operands to f32, and is computed in f32 with `precision_config` `HIGHEST`.
- **Exact ops**: an op that is exact or correctly rounded in any dtype, such as `negate`, `floor`, or `maximum`, stays in the result dtype.

## fp4

- `@main` takes and returns a `float4_e2m1fn_x2` tensor of shape `[..., n]` as an `f4E2M1FN` tensor of shape `[..., n, 2]`, whose element `[..., i, 0]` is the low nibble.
- Inside the module, fp4 is raw bytes, `ui8` of shape `[..., n]`, which only the data movement ops, `view.dtype` among them, and the scaled matrix multiplications accept.

## Storage dtypes

- A dtype that jaxlib's StableHLO lacks, or whose storage rests on an assumption, is stored as the table below shows, both in `@main` and inside the module.
- The StableHLO spec has `complex<f16>` and `complex<bf16>`, but the ops of jaxlib's build reject them.

| dtype                                                                  | definition                                                       | StableHLO                                                                                                                                                      |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `complex32`, `bcomplex32`                                              | assumption: complex64 stores each value                          | `complex<f32>`; a real or imaginary part, `abs`, or `angle` is returned in f16 or bf16, and the parts of a random op's result are rounded to f16 or bf16 first |
| `int2`, `int4`, `uint2`, `uint4`                                       | assumption: one value per byte, as PyTorch stores them, in range | `i2`, `i4`, `ui2`, `ui4`, stored by `view.dtype` as one `i8` or `ui8` each                                                                                     |
| `int1`, `int3`, `int5` to `int7`, `uint1`, `uint3`, `uint5` to `uint7` | assumption: one value per byte, as PyTorch stores them, in range | widened to `i8` or `ui8`                                                                                                                                       |
| `bits1x8`, `bits2x4`, `bits4x2`, `bits8`, `bits16`                     | assumption: raw bits without numeric values                      | `ui8`, or `ui16` for `bits16`, which only the data movement ops accept                                                                                         |
