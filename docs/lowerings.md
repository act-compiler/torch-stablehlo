# Lowerings

This page lists the ops that `torch_stablehlo.lower.LOWER` lowers, the PyTorch definition that each lowering follows, and the StableHLO that it emits.

- [Limitations](limitations.md) lists the ops whose lowering raises `NotImplementedError`.

## Table columns

- **op**: the op's overload, with `aten.` and `.default` dropped.
  - Overloads or ops that share one lowering share a row.
- **definition**: the definition in PyTorch 2.14 that the lowering follows, named by its symbol.
  - A PyTorch Python symbol, such as `torch._refs.add` or a `torch._decomp.decompositions` entry.
  - "ATen kernel" or "ATen composite" for an op with no `_refs` or `_decomp` definition, naming the ATen function where it is not the op's own.
  - A name after the first in a cell shares the first name's namespace.
- **StableHLO**: the StableHLO or CHLO op of a one-to-one lowering, else the formula that the graph computes.
  - A StableHLO op may drop its `stablehlo.` prefix, but a CHLO op always keeps `chlo.`.

## Precision

- **in f32**: computed in PyTorch's opmath type, as [Dtypes](dtypes.md) defines.
  - bf16 and f16 operands are converted to f32 once, and each result is converted back once.
  - An op on f32 or f64 operands is computed in that dtype.
- **Default**: an op whose row has no precision note is computed in the result dtype.
- **rounded once**: intermediate values stay in the computation dtype, and only the final result is converted to the result dtype.

## Elementwise

Module: `torch_stablehlo.lower.elementwise`.

### Arithmetic

| op                                              | definition                       | StableHLO                                                                                                               |
| ----------------------------------------------- | -------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `add.Tensor`, `add.Scalar`                      | `torch._refs.add`                | `stablehlo.add`; with `alpha`, `x + alpha * y` in f32                                                                   |
| `sub.Tensor`, `sub.Scalar`                      | `torch._refs.sub`                | `subtract`; with `alpha`, `x - alpha * y` in f32                                                                        |
| `mul.Tensor`, `mul.Scalar`                      | `torch._refs.mul`                | `multiply`                                                                                                              |
| `div.Tensor`, `div.Scalar`                      | `torch._refs.div`                | `divide`                                                                                                                |
| `maximum`, `minimum`                            | `torch._refs.maximum`, `minimum` | `maximum`, `minimum`                                                                                                    |
| `fmax`, `fmin`                                  | `torch._refs.fmax`, `fmin`       | `maximum` or `minimum`, taking the other operand where one is NaN                                                       |
| `fmod.Tensor`, `fmod.Scalar`                    | `torch._refs.fmod`               | `remainder`                                                                                                             |
| `pow.Tensor_Tensor`, `pow.Scalar`               | `torch._refs.pow`                | `power` in f32                                                                                                          |
| `pow.Tensor_Scalar`                             | `torch._refs.pow`                | in f32: `x` for an exponent of 1, `x * x` for 2, `sqrt(x)` for 0.5, `rsqrt(x)` for -0.5, else `power`                   |
| `atan2`                                         | `torch._refs.atan2`              | `atan2` in f32                                                                                                          |
| `nextafter`                                     | `torch._refs.nextafter`          | `chlo.next_after`                                                                                                       |
| `special_zeta`, `.self_scalar`, `.other_scalar` | `torch._refs.special.zeta`       | `chlo.zeta` in f32                                                                                                      |
| `_add_relu.Tensor`, `_add_relu.Scalar`          | ATen kernel                      | in the result dtype: `clamp(0, a + alpha * b, m)`, where `m` is the dtype's largest value; i8 to i64, f32, and f64 only |
| `_masked_scale`                                 | ATen kernel                      | in f32: `mask * x * scale`, rounded once                                                                                |

### Bits, clamps, and selection

| op                                                                                  | definition                                             | StableHLO                                                                  |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------ | -------------------------------------------------------------------------- |
| `bitwise_and`, `bitwise_or`, `bitwise_xor` (`.Tensor`, `.Scalar`, `.Scalar_Tensor`) | `torch._refs.bitwise_and`, `bitwise_or`, `bitwise_xor` | `stablehlo.and`, `or`, `xor`                                               |
| `bitwise_left_shift` (`.Tensor`, `.Tensor_Scalar`, `.Scalar_Tensor`)                | `torch._refs.bitwise_left_shift`                       | `shift_left`                                                               |
| `__lshift__.Scalar`, `__lshift__.Tensor`                                            | ATen kernel                                            | `shift_left`                                                               |
| `bitwise_right_shift` (`.Tensor`, `.Tensor_Scalar`, `.Scalar_Tensor`)               | `torch._refs.bitwise_right_shift`                      | `shift_right_logical` for unsigned and bool, else `shift_right_arithmetic` |
| `__rshift__.Scalar`, `__rshift__.Tensor`                                            | ATen kernel                                            | as `bitwise_right_shift`                                                   |
| `clamp`, `clamp.Tensor`                                                             | `torch._refs.clamp`                                    | `clamp(lo, x, hi)`; `maximum` or `minimum` when only one bound is given    |
| `hardtanh`                                                                          | `torch._refs.nn.functional.hardtanh`                   | `clamp(min_val, x, max_val)`                                               |
| `where.self`                                                                        | `torch._refs.where`                                    | `select`                                                                   |

### Division and rounding

| op                                                                | definition                  | StableHLO                                                                                                                                                                                  |
| ----------------------------------------------------------------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `div.Tensor_mode`, `div.Scalar_mode`                              | `torch._refs.div`           | `trunc(x / y)` in f32 for `trunc`, and a `divide` on integers; for `floor`, the three rows below                                                                                           |
| `div` floor, float                                                | `torch._refs.div`           | the reference's `_floor_divide_float`: `d = (x - fmod(x, y)) / y`, minus 1 where `fmod(x, y) != 0` and the signs of `x` and `y` differ, then `floor(d)`, plus 1 where `d - floor(d) > 0.5` |
| `div` floor, edge cases                                           | `torch._refs.div`           | `d = 0` gives 0 with the sign of `x / y`, and `y = 0` gives `x / y`                                                                                                                        |
| `div` floor, integer                                              | `torch._refs.div`           | `x / y`, minus 1 where `fmod(x, y) != 0` and the signs of `x` and `y` differ                                                                                                               |
| `remainder.Tensor`, `remainder.Scalar`, `remainder.Scalar_Tensor` | `torch._refs.remainder`     | in f32: `r = fmod(x, y)`, plus `y` where `r != 0` and the signs of `r` and `y` differ                                                                                                      |
| `trunc`                                                           | `torch._refs.trunc`         | `sign(x) * floor(abs(x))`; the identity on integers                                                                                                                                        |
| `round`                                                           | `torch._refs.round`         | `round_nearest_even`; the identity on integers                                                                                                                                             |
| `round.decimals`                                                  | `torch._refs.round`         | in f32: `round_nearest_even(x * 10^d) * 10^-d`                                                                                                                                             |
| `floor`, `ceil`                                                   | `torch._refs.floor`, `ceil` | `floor`, `ceil`; the identity on integers                                                                                                                                                  |
| `gcd`                                                             | `torch._refs.gcd`           | Euclid's algorithm on `abs(x)` and `abs(y)`, in a `while` loop until every remainder is 0                                                                                                  |
| `lcm`                                                             | `torch._refs.lcm`           | `abs(x / g * y)` with `g = gcd(x, y)`, taken as 1 where it is 0; i8 and i16 computed in i32                                                                                                |

### Unary math

| op                               | definition                                   | StableHLO                                                   |
| -------------------------------- | -------------------------------------------- | ----------------------------------------------------------- |
| `neg`, `bitwise_not`             | `torch._refs.neg`, `bitwise_not`             | `negate`, `not`                                             |
| `abs`                            | `torch._refs.abs`                            | `abs`; the identity on bool and unsigned integers           |
| `sign`                           | `torch._refs.sign`                           | `(0 < x) - (x < 0)`, which is 0 for NaN and -0              |
| `relu`                           | `torch._refs.nn.functional.relu`             | `maximum(x, 0)`                                             |
| `cos`, `sin`, `tan`              | `torch._refs.cos`, `sin`, `tan`              | `cosine`, `sine`, `tan` in f32                              |
| `sqrt`, `rsqrt`                  | `torch._refs.sqrt`, `rsqrt`                  | `sqrt`, `rsqrt` in f32                                      |
| `reciprocal`                     | `torch._refs.reciprocal`                     | `1 / x` in f32                                              |
| `exp`, `expm1`                   | `torch._refs.exp`, `expm1`                   | `exponential`, `exponential_minus_one` in f32               |
| `exp2`                           | `torch._refs.exp2`                           | `power(2, x)` in f32                                        |
| `log`, `log1p`                   | `torch._refs.log`, `log1p`                   | `log`, `log_plus_one` in f32                                |
| `log2`, `log10`                  | `torch._refs.log2`, `log10`                  | `log(x) / log(b)` in f32                                    |
| `tanh`                           | `torch._refs.tanh`                           | `tanh` in f32                                               |
| `atan`                           | `torch._refs.atan`                           | `chlo.atan` in f32                                          |
| `acos`, `asin`, `atanh`          | `torch._refs.acos`, `asin`, `atanh`          | `chlo.acos`, `chlo.asin`, `chlo.atanh` in f32               |
| `acosh`, `asinh`, `cosh`, `sinh` | `torch._refs.acosh`, `asinh`, `cosh`, `sinh` | `chlo.acosh`, `chlo.asinh`, `chlo.cosh`, `chlo.sinh` in f32 |

### Error and gamma functions

| op                      | definition                          | StableHLO                                                                      |
| ----------------------- | ----------------------------------- | ------------------------------------------------------------------------------ |
| `erf`, `erfc`, `erfinv` | `torch._refs.erf`, `erfc`, `erfinv` | `chlo.erf`, `chlo.erfc`, `chlo.erf_inv` in f32                                 |
| `lgamma`                | `torch._refs.lgamma`                | `chlo.lgamma` in f32                                                           |
| `digamma`               | `torch._refs.digamma`               | in f32: `chlo.digamma`, with `-1 / x` at `x = +-0` as in ATen's `calc_digamma` |
| `polygamma`             | ATen kernel                         | in f32: `chlo.polygamma(n, x)`, or `digamma` for `n = 0`                       |
| `special_i1e`           | `torch._refs.special.i1e`           | `chlo.bessel_i1e` in f32                                                       |

### Comparisons

| op                                                        | definition                                             | StableHLO                                                          |
| --------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------ |
| `eq`, `ne`, `lt`, `le`, `gt`, `ge` (`.Tensor`, `.Scalar`) | `torch._refs.eq`, `ne`, `lt`, `le`, `gt`, `ge`         | `compare` in the opmath type of the promoted dtype                 |
| `logical_and`, `logical_or`, `logical_xor`                | `torch._refs.logical_and`, `logical_or`, `logical_xor` | `and`, `or`, `xor` of `x != 0`                                     |
| `logical_not`                                             | `torch._refs.logical_not`                              | `not(x != 0)`                                                      |
| `isnan`                                                   | `torch._refs.isnan`                                    | `x != x`                                                           |
| `isinf`                                                   | `torch._refs.isinf`                                    | `chlo.is_inf` of either part of a complex value; false on integers |

- `compare` uses the comparison type of the dtype: `FLOAT` for floating-point and complex dtypes, `UNSIGNED` for bool and unsigned integers, and `SIGNED` for signed integers.

### Activations

| op            | definition                              | StableHLO                                                                                                                                          |
| ------------- | --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sigmoid`     | `torch._refs.sigmoid`                   | in f32: `logistic(x)`, which is `1 / (1 + exp(-x))`                                                                                                |
| `gelu`        | `torch._refs.nn.functional.gelu`        | in f32: `x * 0.5 * (1 + erf(x * sqrt(1/2)))`                                                                                                       |
| `gelu` tanh   | `torch._refs.nn.functional.gelu`        | in f32: `x * 0.5 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`                                                                                |
| `hardsigmoid` | `torch._refs.nn.functional.hardsigmoid` | in f32: `clamp(x / 6 + 0.5, 0, 1)`                                                                                                                 |
| `leaky_relu`  | `torch._refs.nn.functional.leaky_relu`  | in f32: `x` where `x > 0`, else `x * negative_slope`                                                                                               |
| `elu`         | `torch._refs.nn.functional.elu`         | in f32: `x * scale` where `x > 0`, else `(alpha * scale) * expm1(x * input_scale)`                                                                 |
| `glu_jvp`     | ATen kernel                             | in f32: `da * s + glu * (db - s * db)` with `s = 1 / (1 + exp(-b))`, where `b` is the second half of `x`, and `da` and `db` are the halves of `dx` |

### Complex numbers and float parts

| op                                   | definition                           | StableHLO                                                                                                                                                  |
| ------------------------------------ | ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `complex`                            | `torch._refs._conversions.complex`   | `complex(re, im)`                                                                                                                                          |
| `_conj`, `_conj_physical`            | ATen composite                       | `complex(real(x), -imag(x))`; the identity on a real `x`; a Python scalar operand becomes a constant                                                       |
| `polar`                              | `torch._refs._conversions.polar`     | `complex(r * cos(t), r * sin(t))`                                                                                                                          |
| `view_as_real`, `view_as_real_copy`  | ATen kernel                          | `real(x)` and `imag(x)` concatenated along a new last dim                                                                                                  |
| `view_as_complex`                    | `torch._refs.view_as_complex`        | `complex(x[..., 0], x[..., 1])`                                                                                                                            |
| `angle`                              | ATen kernel                          | `atan2(imag(x), real(x))`; for a real `x`, pi below 0 and 0 elsewhere, with NaN kept                                                                       |
| `hypot`                              | `torch._refs.hypot`                  | in f32: `m * sqrt(1 + (n / m)^2)`, with `m` and `n` the larger and smaller of `abs(a)` and `abs(b)`                                                        |
| `hypot` edge cases                   | `torch._refs.hypot`                  | 0 for `m = 0`, and inf where either operand is infinite, even if the other is NaN                                                                          |
| `signbit`                            | `torch._refs.signbit`                | the sign bit: `bitcast_convert` to a signed integer of the same width, then `< 0`; false on unsigned integers                                              |
| `copysign.Tensor`, `copysign.Scalar` | `torch._refs.copysign`               | `where(signbit(b), -abs(a), abs(a))`                                                                                                                       |
| `ldexp.Tensor`                       | `torch._decomp.decompositions.ldexp` | `x * pow(2, e)`, with the power computed in f32 and rounded to the promoted dtype                                                                          |
| `frexp.Tensor`                       | `torch._refs.frexp`                  | `x = m * 2^e` with `0.5 <= abs(m) < 1`, read from the bits; a subnormal is first scaled by `2^nmant`, where `nmant` is the dtype's number of mantissa bits |
| `frexp.Tensor` edge cases            | `torch._refs.frexp`                  | 0, inf, and NaN give `(x, 0)`                                                                                                                              |

## Reductions

Module: `torch_stablehlo.lower.reduce`, with the submodules `reduction`, `statistics`, `histogram`, `order`, and `scan`.

- `var` and `std` of a complex input sum the moments of the real and imaginary parts, as ATen's `std_var_out` does.

### Sums, extrema, and logic

| op                           | definition                 | StableHLO                                                                                                                                         |
| ---------------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sum`, `sum.dim_IntList`     | `torch._refs.sum`          | `stablehlo.reduce` by `add` in the result dtype, accumulating bf16 and f16 in f32                                                                 |
| `prod`, `prod.dim_int`       | `torch._refs.prod`         | `reduce` by `multiply`, accumulating bf16 and f16 in f32                                                                                          |
| `mean`, `mean.dim`           | `torch._refs.mean`         | in f32: `sum(x) / n`, with the input converted once to the computation dtype                                                                      |
| `amax`, `amin`               | `torch._refs.amax`, `amin` | `reduce` by `maximum` or `minimum`, from `-inf`, `inf`, or the integer bound                                                                      |
| `max`, `min`                 | ATen kernel                | `reduce` by `maximum` or `minimum` over every dim                                                                                                 |
| `any`, `any.dim`, `any.dims` | `torch._refs.any`          | `reduce` by `maximum` of `x != 0`, as ui8 for a ui8 input                                                                                         |
| `all`, `all.dim`, `all.dims` | `torch._refs.all`          | `reduce` by `minimum` of `x != 0`, as ui8 for a ui8 input                                                                                         |
| `argmax`, `argmin`           | ATen kernel                | a two-operand `reduce` of `(x, iota)`, giving the first max or min, with NaN ranked above every number                                            |
| `max.dim`, `min.dim`         | ATen kernel                | as `argmax` and `argmin`, also returning the value                                                                                                |
| `hash_tensor`                | ATen kernel                | `reduce` by `xor` of the bits as ui64: floats through f64, signed integers sign-extended to 64 bits, and unsigned integers and bool zero-extended |
| `_aminmax`, `_aminmax.dim`   | ATen kernel `aminmax`      | `(amin, amax)`: `reduce` by `minimum` and `maximum` over `dim`, or over every dim when none is given                                              |

### Moments and histograms

| op                                                       | definition                                 | StableHLO                                                                                                                             |
| -------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| `var.correction`, `std.correction`                       | `torch._refs.var`, `std`                   | in f32: `mean = sum(x) / n`, then `sum((x - mean)^2) / max(n - correction, 0)`, and its `sqrt` for `std`                              |
| `var_mean.correction`, `std_mean.correction`             | `torch._refs.var_mean`, `std_mean`         | as `var` and `std`, also returning `mean`                                                                                             |
| `histc`                                                  | ATen kernel                                | counts in the result dtype, with bins computed in f32: `(x - min) * bins / (max - min)` truncated, with the top edge in the last bin  |
| `histc` bounds                                           | ATen kernel `histc_select_outer_bin_edges` | values outside `[min, max]` and NaN fall in no bin; equal bounds take `x`'s min and max, widened by 1 if those are equal too          |
| `bincount`                                               | ATen kernel                                | `max(max(x) + 1, minlength)` bins, a dynamic dimension, counted by a `scatter` adding 1 or the weight                                 |
| `histogram.bin_ct`, `_histogramdd_bin_edges`             | ATen kernel                                | edges `linspace(lo, hi, bins + 1)` in f32, from `range` or from the min and max, with equal ends widened by 0.5                       |
| `histogram.bins_tensor`, `_histogramdd_from_bin_tensors` | ATen kernel                                | each element's bin is the last edge at or below it, with the top edge in the last bin, and values outside the edges and NaN in no bin |
| `_histogramdd_from_bin_cts`                              | ATen kernel                                | the edges above, then the bins above                                                                                                  |
| histogram weights                                        | ATen kernel `histogramdd_out`              | a `scatter` adding the weights in f32; `density` divides by the total and by each bin's width                                         |

### Order statistics and scans

| op                              | definition                      | StableHLO                                                                                                                                                                                                                                                                                                                                                      |
| ------------------------------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `kthvalue`                      | ATen kernel                     | the `k`-th entry of the stable ascending `sort` along `dim`, NaN largest, and its index                                                                                                                                                                                                                                                                        |
| `median`, `median.dim`          | ATen kernel                     | entry `(n - 1) / 2` of the stable sort, or the first NaN if there is one                                                                                                                                                                                                                                                                                       |
| `nanmedian`, `nanmedian.dim`    | ATen kernel                     | entry `(n - nans - 1) / 2` of the stable sort, the index truncated                                                                                                                                                                                                                                                                                             |
| `mode`                          | ATen kernel                     | the smallest of the most frequent values, found by pairwise equality counts over the sort, and its last index                                                                                                                                                                                                                                                  |
| `cumsum`, `cumprod`             | `torch._refs.cumsum`, `cumprod` | a `reduce_window` prefix scan, or a masked `reduce` along a dynamic dimension, by `add` or `multiply`, accumulated in f32 with each cumulative value converted once                                                                                                                                                                                            |
| `logcumsumexp`, `_logcumsumexp` | ATen kernel                     | in f32: a prefix scan by `max + log1p(exp(min - max))`, which gives that infinity for two equal infinities, with complex values ordered by their real parts; for two equal `+inf` real parts, `log(exp(min) + exp(max))`, with each part of an infinite exponential 0 where its cosine or sine is 0, and the logarithm's modulus infinite where either part is |
| `cummax`, `cummin`              | ATen kernel                     | a two-operand prefix scan of `(x, iota)`: a NaN persists once seen, and ties take the later index                                                                                                                                                                                                                                                              |

## Neural network ops

Module: `torch_stablehlo.lower.nn`.

### Softmax and norms

| op                                                                          | definition                                                                                               | StableHLO                                                                                                                                                                                                                                      |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `_softmax`                                                                  | `torch._decomp.decompositions._softmax`                                                                  | in f32: `exp(x - max) / sum(exp(x - max))`                                                                                                                                                                                                     |
| `_log_softmax`                                                              | `torch._decomp.decompositions._log_softmax`                                                              | in f32: `(x - max) - log(sum(exp(x - max)))`                                                                                                                                                                                                   |
| `logsumexp`                                                                 | `torch._refs.logsumexp`                                                                                  | `log(sum(exp(x - m))) + m`, where `m` is the max (of the real parts for a complex `x`), or 0 where that max is infinite; in the input dtype, except `exp`, `log`, and the sum, which run in f32                                                |
| `native_layer_norm`                                                         | `torch._refs.native_layer_norm`                                                                          | in f32: `(x - mean) * rsqrt(var + eps) * weight + bias` over the trailing dims, also returning `mean` and `rstd`                                                                                                                               |
| `native_group_norm`                                                         | `torch._refs.native_group_norm`                                                                          | as `native_layer_norm` over each group, with `weight` and `bias` per channel                                                                                                                                                                   |
| `rms_norm`, `_fused_rms_norm`                                               | ATen composite, `torch._decomp.decompositions._fused_rms_norm`                                           | in f32: `x * rsqrt(sum(x * x) / n + eps) * weight`, where `eps` defaults to the machine epsilon of `x`'s computation dtype, f32 or f64; `_fused_rms_norm` also returns `rstd`                                                                  |
| `_native_batch_norm_legit_no_training`                                      | `torch._decomp.decompositions._native_batch_norm_legit_no_training`                                      | in f32: `(x - running_mean) * rsqrt(running_var + eps) * weight + bias`                                                                                                                                                                        |
| `_native_batch_norm_legit.no_stats`                                         | `torch._decomp.decompositions._native_batch_norm_legit_no_stats`                                         | in f32: the batch's biased moments over every dim but dim 1, then as above, also returning `mean` and `rstd`                                                                                                                                   |
| `_native_batch_norm_legit_functional`, `_batch_norm_with_update_functional` | `torch._decomp.decompositions._native_batch_norm_legit_functional`, `_batch_norm_with_update_functional` | as above; in training, also returning `momentum * batch + (1 - momentum) * running`, the variance's batch term times `n / (n - 1)`; outside training, the running stats as given; the reserve of `_batch_norm_with_update_functional` is zeros |
| `_masked_softmax`                                                           | ATen kernel `host_softmax`                                                                               | in f32: `exp(x - max)` over the kept entries and 0 at masked ones, times `1 / sum`, rounded once; a fully masked row is NaN                                                                                                                    |
| `_masked_softmax` masks                                                     | ATen kernel                                                                                              | true masks an entry out; for a 4-D input, a 2-D mask is `[L, L]` over the last two dims for `mask_type` 0, and `[B, L]` over the first and last dims for `mask_type` 1                                                                         |
| `batch_norm_update_stats`                                                   | ATen kernel                                                                                              | in f32: the batch's mean and biased variance per channel, as `batch_norm` computes them; the running stats, which its kernel updates in place, are not returned                                                                                |

- Moments take two passes: `mean = sum(x) / n`, then `var = sum((x - mean)^2) / n`.
- A training batch norm rounds `(1 - momentum) * running` to the running stat's dtype, as the decomposition does.

### Attention

| op                                     | definition                                          | StableHLO                                                                                                                                                                               |
| -------------------------------------- | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scaled_dot_product_attention`         | ATen composite `_scaled_dot_product_attention_math` | in f32: `softmax((q * sqrt(s)) (k * sqrt(s))^T + mask) v` with `s = scale` or `1 / sqrt(d)`, rounded once                                                                               |
| `scaled_dot_product_attention` masks   | ATen composite `_safe_softmax`                      | a bool or causal mask adds 0 or `-inf`, a float mask adds itself, and a row of all `-inf` gives 0                                                                                       |
| `scaled_dot_product_attention` options | ATen composite `_scaled_dot_product_attention_math` | a negative `scale` negates `q`'s factor; grouped-query attention repeats the `k` and `v` heads                                                                                          |
| `_transform_bias_rescale_qkv`          | ATen kernel `cpu_transform_bias_rescale_qkv`        | in f32: `qkv + bias` split into q, k and v of shape `[b, heads, t, d / heads]`, q times `1 / sqrt(d / heads)`, each rounded once                                                        |
| `_native_multi_head_attention`         | ATen kernel                                         | ATen's CPU kernel, with each step rounded as its op: the projections, `_transform_bias_rescale_qkv`, `q k^T`, softmax or `_masked_softmax`, the product with v, and the output `linear` |
| `_native_multi_head_attention` weights | ATen kernel                                         | the softmax per head, or its mean over the heads when `average_attn_weights`; empty without `need_weights`                                                                              |

### Distances

| op                          | definition                          | StableHLO                                                                                                                                                                                                                              |
| --------------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `linalg_vector_norm`        | `torch._refs.linalg.vector_norm`    | in f32: `sum(abs(x)^p)^(1 / p)`, with `abs` dropped for an even `p` on a real `x`, and `p = 2` as `x * x` and `sqrt`                                                                                                                   |
| `linalg_vector_norm` orders | `torch._refs.linalg.vector_norm`    | `sum(x != 0)` for `p = 0`; `max(abs(x))` or `min(abs(x))` in the input dtype for `+-inf`; `abs(x)` for a finite nonzero `p` when every reduced dim has size 1                                                                          |
| `dist`                      | `torch._decomp.decompositions.dist` | `linalg_vector_norm(a - b, p)`, with the difference in the operands' promoted dtype, complex included                                                                                                                                  |
| `_cdist_forward`            | ATen kernel                         | following `cdist_impl`: in f32, `linalg_vector_norm(x1[i] - x2[j], p)` for each pair of rows, broadcasting the batch dims                                                                                                              |
| `_cdist_forward` `p = 2`    | ATen kernel                         | with `compute_mode` 1, or 0 and more than 25 rows on either side: `_euclidean_dist`, `[-2 x1, norm(x1)^2, 1]` times `[x2, 1, norm(x2)^2]`, clamped at 0, then its `sqrt`; for a dynamic row count, `stablehlo.if` chooses on the count |
| `_pdist_forward`            | ATen kernel                         | in f32: `linalg_vector_norm(x[i] - x[j], p)` for `i < j`, in row order                                                                                                                                                                 |
| `linalg__powsum`            | ATen kernel `linalg__powsum_slow`   | `x` in `dtype` if given, and an integer `x` in i64; `pow(abs(x), ord)` in the opmath type, rounded to its dtype; then its `sum` over `dims` in the opmath type                                                                         |

### Recurrent cells

| op                      | definition                      | StableHLO                                                                                                                               |
| ----------------------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `_thnn_fused_lstm_cell` | ATen kernel `lstm_cell_forward` | in f32: gates `ig + hg + ib + hb`, `cy = f cx + i g`, `hy = o tanh(cy)`, and the activated gates `[i, f, g, o]`, each rounded once      |
| `_thnn_fused_gru_cell`  | ATen kernel `gru_cell_forward`  | in f32: `r` and `z` from `ig + hg + ib + hb`, `n = tanh(in + ibn + r (hn + hbn))`, `hy = n + z (hx - n)`, and `[r, z, n, hx, hn + hbn]` |

## Spatial ops

Module: `torch_stablehlo.lower.spatial`.

### Convolution and pooling

| op                                                                                          | definition                                                                        | StableHLO                                                                                                                                                                 |
| ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `convolution`, `_convolution`                                                               | ATen kernel                                                                       | `stablehlo.convolution` in f32, rounded once to the result dtype, then `bias` added in the result dtype; `_convolution`'s backend flags are ignored                       |
| `convolution`, transposed                                                                   | ATen kernel                                                                       | the input dilated by the stride and convolved with each group's flipped kernel, the feature dims swapped                                                                  |
| `_slow_conv2d_forward`, `slow_conv3d_forward`, `slow_conv_dilated2d`, `slow_conv_dilated3d` | ATen kernel                                                                       | `convolution` with one group                                                                                                                                              |
| `slow_conv_transpose2d`, `slow_conv_transpose3d`                                            | ATen kernel                                                                       | transposed `convolution` with one group                                                                                                                                   |
| `conv_tbc`                                                                                  | ATen composite                                                                    | from the bias, each kernel tap adds one `dot_general` over the time steps that it reaches, as an `addmm_`: in f32, rounded to the result dtype per tap                    |
| `max_pool2d_with_indices`, `max_pool3d_with_indices`                                        | `torch._decomp.decompositions.max_pool2d_with_indices`, `max_pool3d_with_indices` | a two-operand `reduce_window` of `(x, flat iota)`; the first max wins, and NaN ranks above every number                                                                   |
| `avg_pool2d`, `avg_pool3d`                                                                  | ATen kernel                                                                       | in f32: the `reduce_window` sum divided by ATen's divisor or `divisor_override`, with the window clipped to the padded input, and to the input unless `count_include_pad` |
| `_adaptive_avg_pool2d`, `_adaptive_avg_pool3d`                                              | `torch._decomp.decompositions.adaptive_avg_pool2d`, ATen kernel                   | in f32: each window `[floor(i * n / o), ceil((i + 1) * n / o))` summed and divided by its size                                                                            |
| `adaptive_max_pool2d`, `adaptive_max_pool3d`                                                | `torch._decomp.decompositions.adaptive_max_pool2d`, `adaptive_max_pool3d`         | each adaptive window's max and the flat index of its first max, or of its last NaN for uneven windows, as in the kernel                                                   |

## Indexing

Module: `torch_stablehlo.lower.index`.

### Gathers and scatters

| op                                       | definition                                   | StableHLO                                                                                                                                                       |
| ---------------------------------------- | -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `index_select`                           | `torch._refs.index_select`                   | `stablehlo.gather` of full slices along `dim`                                                                                                                   |
| `gather`                                 | ATen kernel                                  | `gather` of single elements at iota coordinates, with `index` at `dim`; a 0-dim `x` broadcast over the index; an empty constant along an empty dim              |
| `scatter.src`, `scatter.value`           | ATen kernel                                  | `scatter` replacing elements                                                                                                                                    |
| `scatter_add`                            | ATen kernel                                  | `scatter` adding in f32, every duplicate's sum rounded once                                                                                                     |
| `scatter_reduce.two`                     | ATen kernel                                  | `scatter` by `add`, `multiply`, `maximum`, or `minimum`, with sums and products in f32; unless `include_self`, `x`'s own element is first reset to the identity |
| `scatter_reduce` mean                    | ATen kernel                                  | the sum divided by the count of reduced elements, at least 1, floored for integers                                                                              |
| `scatter.reduce`, `scatter.value_reduce` | ATen kernel                                  | as `scatter_reduce.two` with `sum` or `prod`, `src` first converted to `x`'s dtype                                                                              |
| `index_reduce`                           | ATen kernel                                  | as `scatter_reduce.two`, with slice `j` of `src` along `dim` reduced at `index[j]`                                                                              |
| `put`                                    | ATen kernel                                  | `scatter` into a flat `x`, replacing or adding in f32, with a negative index wrapped by the element count                                                       |
| `slice_scatter`                          | `torch._decomp.decompositions.slice_scatter` | `dynamic_update_slice` for step 1, else a `scatter` at rows `start + i * step`; a data-dependent start, or one wrapped by a dynamic dimension, as an i64 scalar |
| `select_scatter`                         | `torch._refs.select_scatter`                 | `dynamic_update_slice` of `src` at `index` along `dim`; a data-dependent index, or one wrapped by a dynamic dimension, as an i64 scalar                         |

### Advanced indexing and masks

| op                                   | definition  | StableHLO                                                                                                                                                                                             |
| ------------------------------------ | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `index.Tensor`                       | ATen kernel | `gather` at the index tensors, broadcast and stacked, with a negative index wrapped by its dim's size; a bool index among others gives its true coordinates as i64 indices, as in `expandTensors`     |
| `index.Tensor`, bool                 | ATen kernel | one bool index: its true elements in row-major order, a dynamic count                                                                                                                                 |
| `index_put`, `_index_put_impl`       | ATen kernel | `scatter` replacing, or adding in f32 with `accumulate`, every duplicate's sum rounded once; a bool index among others as i64 indices, as in `expandTensors`; `_index_put_impl`'s `unsafe` is ignored |
| `index_put`, `_index_put_impl`, bool | ATen kernel | one bool index: the `i`-th true element takes row `i` of `values`, added in `x`'s dtype with `accumulate`                                                                                             |
| `nonzero`                            | ATen kernel | the row-major coordinates of each nonzero element, packed by a `scatter` at their running count, a dynamic count                                                                                      |
| `nonzero_static`                     | ATen kernel | `nonzero`'s first `size` rows, then rows of `fill_value`                                                                                                                                              |
| `masked_select`                      | ATen kernel | `x` and `mask` broadcast, then the elements where `mask` is true in row-major order, a dynamic count                                                                                                  |
| `masked_scatter`                     | ATen kernel | `x` and `mask` broadcast, the `i`-th true element taking `src`'s `i`-th element in row-major order                                                                                                    |

### Sorting and searching

| op                                           | definition                                               | StableHLO                                                                                                                                                                              |
| -------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sort`, `sort.stable`                        | ATen kernel                                              | a stable `stablehlo.sort` of `(x, iota)`, floats by `TOTALORDER` with every NaN as +NaN and -0 as +0                                                                                   |
| `topk`                                       | ATen kernel                                              | the first `k` entries of the stable sort, descending for `largest`                                                                                                                     |
| `searchsorted.Tensor`, `searchsorted.Scalar` | ATen kernel                                              | an unrolled binary search per value in `ceil(log2(n + 1))` steps, or a `while` loop of halvings for a dynamic `n`, through `sorter`, in the promoted dtype                             |
| `bucketize.Tensor`, `bucketize.Scalar`       | `torch._refs.bucketize`                                  | `searchsorted` of `x` in the 1-D `boundaries`                                                                                                                                          |
| `repeat_interleave.Tensor`                   | `torch._inductor.decomposition.repeat_interleave_Tensor` | output `i` is the binary search (`searchsorted` right) of `i` in the running sums of `repeats`, clamped to `n - 1`; `output_size` elements, else `sum(repeats)` as a dynamic dimension |
| `_unique2`, `_unique`                        | ATen kernel                                              | a stable sort, then run starts by `!=`, a dynamic count of values, with the inverse indices and counts; always sorted                                                                  |
| `unique_dim`                                 | ATen kernel                                              | as `_unique2` over the slices along `dim`, sorted lexicographically and compared elementwise; a dynamic slice length by a `while` loop of stable sorts, one per column, the last first |
| `unique_consecutive`                         | ATen kernel                                              | as `_unique2`, without the sort                                                                                                                                                        |

- In `unique`, a NaN equals nothing, so each NaN is a separate value.
- For a dynamic row count, `unique` finds run starts by comparing each row with the one before it, from a copy that a `pad` shifts down by one row.

### Embeddings, segments, and views

| op                                              | definition                                 | StableHLO                                                                                                                                                                                                                                     |
| ----------------------------------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `embedding`                                     | `torch._decomp.decompositions.embedding`   | `gather` of `weight`'s rows                                                                                                                                                                                                                   |
| `_embedding_bag`, `_embedding_bag_forward_only` | ATen kernel                                | per bag, the rows other than `padding_idx`'s summed (times `per_sample_weights`) or averaged in f32, or their max; 0 for an empty bag                                                                                                         |
| `_embedding_bag` outputs                        | ATen kernel                                | `offset2bag` contains each index's bag, and `bag_size` the row counts; `max_indices` contains, in max mode, the first row at each max, -1 for an empty bag, and in other modes `bag_size`, or nothing where the meta kernel declares it empty |
| `embedding_renorm`                              | ATen kernel                                | each indexed row whose norm exceeds `max_norm` scaled by `max_norm / (norm + 1e-7)`: the norm in the weight dtype, the comparison and scale in f64, and the product in f32                                                                    |
| `segment_reduce`                                | ATen kernel                                | each segment's elements reduced from `initial` or the identity, with sums and products in f32; a mean divided by its length; an empty segment gives `initial` or NaN                                                                          |
| `as_strided`, `as_strided_copy`                 | `torch._refs.as_strided`                   | `gather` at storage positions `offset + sum(i_d * stride_d)` of the contiguous input, with the sizes, strides, and offset as i64 scalars for a dynamic dimension; an empty constant for no elements                                           |
| `as_strided_scatter`                            | `torch._refs.as_strided_scatter`           | `scatter` of `src` at those positions                                                                                                                                                                                                         |
| `diagonal`, `diagonal_copy`                     | `torch._refs.diagonal`                     | as `as_strided`, with the two dims replaced by one last dim whose stride is the sum of theirs                                                                                                                                                 |
| `diagonal_scatter`                              | `torch._refs.diagonal_scatter`             | `scatter` of `src` into the diagonal's positions                                                                                                                                                                                              |
| `tril_indices`, `triu_indices`                  | `torch._refs.tril_indices`, `triu_indices` | the reference's trapezoid and rectangle index pairs, with the trapezoid computed in f64 as the reference does                                                                                                                                 |

- `_embedding_bag`: `bag_size` and `max_indices` follow the CUDA kernel on every device.

## Shapes, padding, and creation

Module: `torch_stablehlo.lower.tensor`, with the submodules `shape`, `padding`, `create`, `bitcast`, and `scalar`.

### Views and copies

| op                                                                          | definition                                                                     | StableHLO                                                                                                                                                                                                                                        |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `clone`, `alias`, `detach`, `detach_copy`, `prims.copy_strided`             | `torch._refs.clone`, `alias`, `torch._decomp.decompositions.nop_decomposition` | the operand itself                                                                                                                                                                                                                               |
| `_to_copy`, `prims.convert_element_type`                                    | `torch._decomp.decompositions._to_copy`, `torch._prims.convert_element_type`   | `stablehlo.convert` to the result dtype, or nothing when the dtypes are equal; a Python scalar becomes a constant                                                                                                                                |
| `copy`                                                                      | ATen composite                                                                 | `src` converted to `dst`'s dtype and broadcast to its shape                                                                                                                                                                                      |
| `view`, `view_copy`, `_unsafe_view`, `_reshape_copy`, `_reshape_alias_copy` | `torch._refs.view`, `torch._decomp.decompositions._reshape_alias`              | `reshape`, or `dynamic_reshape` for a dynamic dimension; `_reshape_alias_copy`'s stride is ignored                                                                                                                                               |
| `unsqueeze`, `squeeze`, `squeeze.dim`, `squeeze.dims`                       | `torch._refs.unsqueeze`, `squeeze`                                             | `reshape`                                                                                                                                                                                                                                        |
| `permute`, `permute_copy`, `t`, `transpose.int`                             | `torch._refs.permute`, `t`, `transpose`                                        | `transpose`                                                                                                                                                                                                                                      |
| `expand`                                                                    | `torch._refs.expand`                                                           | `broadcast_in_dim`, or `dynamic_broadcast_in_dim` for a dynamic dimension                                                                                                                                                                        |
| `flip`                                                                      | `torch._refs.flip`                                                             | `reverse`; a 0-dim `x` unchanged                                                                                                                                                                                                                 |
| `roll`                                                                      | `torch._refs.roll`                                                             | per dim, the last `shift` rows concatenated before the rest                                                                                                                                                                                      |
| `repeat`                                                                    | `torch._refs.repeat`                                                           | `broadcast_in_dim` to `(r1, s1, r2, s2, ...)`, then `reshape`                                                                                                                                                                                    |
| `set.source_Tensor`                                                         | ATen kernel `set_`                                                             | `source` itself                                                                                                                                                                                                                                  |
| `view.dtype`                                                                | ATen kernel                                                                    | the bytes regrouped along the last dim: `bitcast_convert` to the result element type, through `ui8` bytes when the sizes differ; bool and the sub-byte integers as the byte they convert to, and a complex value as its real and imaginary parts |

### Slices and joins

| op                                                      | definition                                                           | StableHLO                                                                                                                                                                                                                                      |
| ------------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `slice.Tensor`, `slice_copy.Tensor`                     | `torch._decomp.decompositions.slice_forward`                         | `slice` with the bounds wrapped and clamped; for a dynamic dimension, one `dynamic_gather` of one window for step 1, or of each row for another step; a data-dependent or symbolic start, with static sizes and step 1, by one `dynamic_slice` |
| `narrow_copy`                                           | `torch._refs.narrow`                                                 | `slice` of `length` rows from `start`; for a dynamic dimension, one `dynamic_gather`; a data-dependent or symbolic start, with static sizes, by one `dynamic_slice`                                                                            |
| `select.int`, `select_copy.int`                         | ATen kernel                                                          | `slice` and `reshape`; a tensor index, wrapped by the size, by one `dynamic_slice`; a dynamic dimension by one `dynamic_gather`                                                                                                                |
| `unbind_copy.int`                                       | `torch._refs.unbind`                                                 | one `slice` per index along `dim`                                                                                                                                                                                                              |
| `split_with_sizes`, `split.Tensor`, `split_copy.Tensor` | `torch._refs.split_with_sizes`, `torch._decomp.decompositions.split` | consecutive `slice`s along `dim`                                                                                                                                                                                                               |
| `cat`                                                   | `torch._refs.cat`                                                    | `concatenate` of the operands converted to the result dtype, with legacy 1-D empty tensors dropped                                                                                                                                             |
| `unfold`                                                | `torch._refs.unfold`                                                 | `size` strided `slice`s, one every `step`, concatenated along a new last dim                                                                                                                                                                   |

### Sizes and scalars

| op                                                                                                                                                                                                                                                                  | definition                      | StableHLO                                                                                                                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sym_size.int`                                                                                                                                                                                                                                                      | ATen kernel                     | the static size, or `get_dimension_size` for a dynamic one, as i64                                                                                                                                                               |
| `operator.add`, `sub`, `mul`, `truediv`, `floordiv`, `mod`, `pow`, `neg`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `and_`, `or_`, `lshift`, `rshift`, `math.floor`, `ceil`, `trunc`, `round`, `torch.sym_float`, `sym_not`, `sym_ite`, `sym_max`, `sym_min`, `_sym_sqrt` | the program's scalar arithmetic | the SymInt, SymFloat, or SymBool expression as i64, f64, or i1; `//` and `%` floored, `round` to even, `&` and `\|` bitwise on integers, `<<` and `>>` by a `power` of 2, and `>>` by more than 62 giving the sign, as in Python |
| `operator.getitem`                                                                                                                                                                                                                                                  | `torch.fx`                      | the indexed result of a multi-result op                                                                                                                                                                                          |
| `_local_scalar_dense`                                                                                                                                                                                                                                               | ATen kernel                     | the single element as a 0-dim value: an integer as i64, a float as f64, and a bool unchanged                                                                                                                                     |

### Padding

| op                                                            | definition                                      | StableHLO                                                                                                                                                                                           |
| ------------------------------------------------------------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `constant_pad_nd`                                             | `torch._refs.constant_pad_nd`                   | `stablehlo.pad` with `value`, a negative pad cropping                                                                                                                                               |
| `reflection_pad1d`, `reflection_pad2d`, `reflection_pad3d`    | `torch._decomp.decompositions._reflection_pad`  | per dim, last first: the rows past each edge sliced and reversed about it, then concatenated, a negative pad cropping; a dynamic dimension by one `gather` of rows `last - abs(last - abs(i - lo))` |
| `replication_pad1d`, `replication_pad2d`, `replication_pad3d` | `torch._decomp.decompositions._replication_pad` | per dim, last first: the edge row broadcast past each edge, then concatenated, a negative pad cropping; a dynamic dimension by one `gather` of rows `clamp(i - lo, 0, n - 1)`                       |

### Creation

| op                                                                                                              | definition                                                                                             | StableHLO                                                                                                                                                                                                   |
| --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `full`, `full_like`, `fill.Scalar`                                                                              | `torch._refs.full`, `full_like`, `fill`                                                                | a `stablehlo.constant` of a Python value, broadcast for a dynamic dimension; a symbolic value converted and broadcast                                                                                       |
| `zeros`, `zeros_like`, `new_zeros`, `ones`, `ones_like`, `new_ones`, `_new_zeros_with_same_feature_meta`, `set` | `torch._refs.zeros`, `zeros_like`, `new_zeros`, `ones`, `ones_like`, `new_ones`                        | `constant` 0 or 1                                                                                                                                                                                           |
| `empty.memory_format`, `empty_like`, `empty_strided`, `empty_permuted`, `new_empty`, `new_empty_strided`        | `torch._refs.empty`, `empty_like`, `empty_strided`, `empty_permuted`, `new_empty`, `new_empty_strided` | `constant` 0                                                                                                                                                                                                |
| `scalar_tensor`                                                                                                 | `torch._refs.scalar_tensor`                                                                            | a 0-dim `constant`, or a symbolic value converted                                                                                                                                                           |
| `resize`                                                                                                        | ATen kernel                                                                                            | `x` flattened in storage order, cut or padded with 0, and reshaped to `size` in `memory_format`'s layout; for a dynamic dimension, `dynamic_pad` by `max(m - n, 0)`, then `dynamic_gather` to `m`           |
| `arange`, `arange.start`, `arange.start_step`                                                                   | `torch._refs.arange`                                                                                   | `start + step * iota`: for an integer dtype, in that dtype; for a float dtype, in i64 for integer arguments, else in f32, rounded once; a dynamic length by `dynamic_iota`                                  |
| `linspace` (`.default`, `.Tensor_Tensor`, `.Tensor_Scalar`, `.Scalar_Tensor`)                                   | `torch._refs.linspace`                                                                                 | in f32: `start + step * i` for `i < steps / 2`, else `end - step * (steps - 1 - i)`; for a complex dtype, in that dtype; for an integer or bool dtype, in f64 with a tensor end, else in the default dtype  |
| `linspace` step                                                                                                 | `torch._refs.linspace`                                                                                 | `step = (end - start) / (steps - 1)`, in f64 for tensor ends; for one step, `start` alone, and a tensor `start` read through f64 for a complex dtype                                                        |
| `logspace` (`.default`, `.Tensor_Tensor`, `.Tensor_Scalar`, `.Scalar_Tensor`)                                   | `torch._refs.logspace`                                                                                 | `base ^ x` over `linspace`'s points, both in f64, rounded once; for complex ends, in the complex counterpart of the default dtype; for an integer dtype, float ends truncated and tensor ends rounded to it |
| `range.step`, `range`                                                                                           | ATen kernel `range_out`                                                                                | `start + step * iota` in the CPU accumulate type, rounded once: f64 for f32 and f64, f32 for bf16 and f16, and i64 for integers                                                                             |

## Linear algebra

Module: `torch_stablehlo.lower.linalg`.

### Contractions

| op                      | definition                                           | StableHLO                                                                                                           |
| ----------------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `mm`, `bmm`             | ATen kernel                                          | `stablehlo.dot_general`, accumulating bf16, f16, and f32 in f32                                                     |
| `mv`, `dot`             | `torch._decomp.decompositions.mv`, `torch._refs.dot` | `dot_general`, as `mm`                                                                                              |
| `addmm`, `baddbmm`      | `torch._decomp.decompositions.addmm`, `baddbmm`      | in f32: `alpha * (a b) + beta * bias`, with the product accumulated in f32 and rounded once; no bias for `beta = 0` |
| `addmv`                 | `torch._decomp.decompositions.addmv`                 | in f32: `alpha * (m v) + beta * bias`, as `addmm`                                                                   |
| `addbmm`                | ATen composite                                       | in f32: `alpha * sum_b(b1[b] b2[b]) + beta * bias`, with one `dot_general` that also contracts the batch            |
| `addr`                  | `torch._refs.addr`                                   | in f32: `beta * bias + alpha * outer(u, v)`, rounded once; no bias for `beta = 0`                                   |
| `_trilinear`            | ATen composite                                       | in f32: the three inputs unsqueezed at their `expand` dims, multiplied, and summed over `sumdim`                    |
| `mm.dtype`, `bmm.dtype` | ATen kernel                                          | as `mm` and `bmm`, into the `out_dtype`: bf16 and f16 into f32                                                      |
