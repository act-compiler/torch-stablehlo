"""Random bits from `stablehlo.rng_bit_generator`, and PyTorch's distributions sampled from them.

Every random op reads and advances `B.rng`, the RNG state that `@main` takes and returns.
"""

import math

import torch

from ...builder import opmath, shape_of, shlo, static, storage_dtype, tensor_type
from ...compare import compare_values
from .. import lowers

# Mantissa digits of each float dtype, as `std::numeric_limits<T>::digits`
DIGITS = {torch.float64: 53, torch.float32: 24, torch.float16: 11, torch.bfloat16: 8}
# Random op targets: a program that uses one takes and returns `rng_state`.
RANDOM = set()


def lowers_random(*targets):
    RANDOM.update(targets)
    return lowers(*targets)


def seeded(node):
    """Whether FX `node` uses the RNG state: a random op, or attention with nonzero dropout."""
    from ..nn import attention

    if node.target in (torch.ops.aten.scaled_dot_product_attention.default, *attention.FUSED):
        return attention.schema_args(node)['dropout_p'] != 0
    return node.target in RANDOM


def bits(B, sizes, dtype):
    """Random ui32 or ui64 bits of the static shape `sizes`, advancing `B.rng`."""
    if not static(sizes):
        raise NotImplementedError(
            f'{B.node.target} with a dynamic dimension is not supported: '
            '`stablehlo.rng_bit_generator` needs a static shape. Export with static shapes.'
        )
    algorithm = shlo.RngAlgorithmAttr.get('THREE_FRY')
    op = shlo.RngBitGeneratorOp(B.rng.type, tensor_type(sizes, dtype), algorithm, B.rng)
    B.rng = op.results[0]
    return op.results[1]


def uniform(B, sizes, dtype):
    """ATen's `uniform_real`: U[0, 1) samples representable in `dtype`, in its opmath type."""
    if dtype not in DIGITS:
        raise NotImplementedError(
            f'{B.node.target} does not support {dtype}: ATen draws U[0, 1) only in float16, '
            'bfloat16, float32, and float64.'
        )
    digits = DIGITS[dtype]
    raw = torch.uint64 if dtype == torch.float64 else torch.uint32
    # The low `digits` bits, times `2 ** -digits`
    v = shlo.AndOp(bits(B, sizes, raw), B.const(2**digits - 1, raw, sizes)).result
    acc = opmath(dtype)
    return shlo.MulOp(B.convert(v, acc), B.const(2.0**-digits, acc, sizes)).result


def standard_normal(B, sizes, dtype):
    """ATen's `normal_distribution`: Box-Muller N(0, 1) samples for `dtype`, in its opmath type."""
    # `sqrt(-2 * log1p(-u2)) * cos(2 * pi * u1)`
    u1, u2 = uniform(B, sizes, dtype), uniform(B, sizes, dtype)
    acc = opmath(dtype)
    log = shlo.Log1pOp(shlo.NegOp(u2).result).result
    r = shlo.SqrtOp(shlo.MulOp(B.const(-2.0, acc, sizes), log).result).result
    theta = shlo.MulOp(B.const(2 * math.pi, acc, sizes), u1).result
    return shlo.MulOp(r, shlo.CosineOp(theta).result).result


def parts(B, sizes, dtype, draw):
    """`draw(sizes, dtype)`, or for a complex `dtype`, one draw per part in its real dtype."""
    if not dtype.is_complex:
        return draw(sizes, dtype)
    real, part = dtype.to_real(), storage_dtype(dtype).to_real()
    # Each part rounded to the real dtype, as in ATen, then upcast
    re, im = (B.convert(B.convert(draw(sizes, real), real), part) for _ in range(2))
    return shlo.ComplexOp(re, im).result


def affine(B, x, scale, shift, sizes, acc):
    """`x * scale + shift` in `acc`, where `scale` and `shift` are Python scalars or FX nodes."""
    if isinstance(scale, torch.fx.Node) or scale != 1:
        x = shlo.MulOp(x, B.operand(scale, sizes, acc)).result
    if isinstance(shift, torch.fx.Node) or shift != 0:
        x = shlo.AddOp(x, B.operand(shift, sizes, acc)).result
    return x


def dropout_mask(B, sizes, p, dtype):
    """Dropout's keep mask of shape `sizes`: true where a U[0, 1) sample for `dtype` exceeds `p`."""
    acc = opmath(dtype)
    return compare_values(uniform(B, sizes, dtype), B.const(p, acc, sizes), 'GT', acc)


def dropout(B, x, p, dtype):
    """`native_dropout`'s decomposition: `x` masked and scaled by `1 / (1 - p)`, and the mask."""
    sizes, acc = shape_of(x), opmath(dtype)
    if p == 1:
        return B.const(0, dtype, sizes), B.const(False, torch.bool, sizes)
    keep = dropout_mask(B, sizes, p, dtype)
    kept = shlo.SelectOp(keep, B.convert(x, acc), B.const(0, acc, sizes)).result
    scaled = shlo.MulOp(kept, B.const(1.0 / (1.0 - p), acc, sizes)).result
    return B.convert(scaled, dtype), keep


@lowers_random(
    torch.ops.aten.rand.default,
    torch.ops.aten.rand.generator,
    torch.ops.aten.rand_like.default,
    torch.ops.aten.rand_like.generator,
)
def rand(B, node, *args, **kwargs):
    sizes, dtype = B.out(node)
    return B.convert(parts(B, sizes, dtype, lambda s, d: uniform(B, s, d)), dtype)


@lowers_random(torch.ops.aten.uniform.default)
def uniform_op(B, node, x, *args, **kwargs):
    sizes, dtype = B.out(node)
    low = args[0] if args else kwargs.get('from', 0.0)
    high = args[1] if len(args) > 1 else kwargs.get('to', 1.0)

    # ATen's `uniform_real`: `u * (to - from) + from`
    def draw(s, d):
        return affine(B, uniform(B, s, d), high - low, low, s, opmath(d))

    return B.convert(parts(B, sizes, dtype, draw), dtype)


def normal_values(B, sizes, dtype, mean, std):
    """`std * z + mean` for `dtype` in the opmath type, where a complex `z` has unit variance."""
    if not dtype.is_complex:
        return affine(B, standard_normal(B, sizes, dtype), std, mean, sizes, opmath(dtype))

    # Each part scaled by `1 / sqrt(2)`, as ATen's `normal_impl_` does through `view_as_real`
    def draw(s, d):
        return affine(B, standard_normal(B, s, d), 1 / math.sqrt(2), 0, s, opmath(d))

    # Scaled in the complex dtype, as in the reference's `normal`
    return affine(B, parts(B, sizes, dtype, draw), std, mean, sizes, dtype)


@lowers_random(
    torch.ops.aten.randn.default,
    torch.ops.aten.randn.generator,
    torch.ops.aten.randn_like.default,
    torch.ops.aten.randn_like.generator,
)
def randn(B, node, *args, **kwargs):
    sizes, dtype = B.out(node)
    return B.convert(normal_values(B, sizes, dtype, 0.0, 1.0), dtype)


@lowers_random(
    torch.ops.aten.normal_functional.default,
    torch.ops.aten.normal.float_float,
    torch.ops.aten.normal.Tensor_float,
    torch.ops.aten.normal.float_Tensor,
    torch.ops.aten.normal.Tensor_Tensor,
)
def normal(B, node, *args, **kwargs):
    sizes, dtype = B.out(node)
    if node.target == torch.ops.aten.normal_functional.default:
        args = args[1:]
    mean = args[0] if args else kwargs.get('mean', 0.0)
    std = args[1] if len(args) > 1 else kwargs.get('std', 1.0)
    # The reference's `std * z + mean`, in the opmath type
    return B.convert(normal_values(B, sizes, dtype, mean, std), dtype)


@lowers_random(torch.ops.aten.log_normal.default)
def log_normal(B, node, x, mean=1.0, std=2.0, **kwargs):
    sizes, dtype = B.out(node)
    # The reference's `exp(std * z + mean)`, in the opmath type
    z = affine(B, standard_normal(B, sizes, dtype), std, mean, sizes, opmath(dtype))
    return B.convert(shlo.ExpOp(z).result, dtype)


def exponential_values(B, sizes, dtype, rate):
    """Exp(rate) samples for `dtype` in its opmath type, following the reference's `exponential`."""
    acc = opmath(dtype)
    # `-1 / rate * log(v)` with `v = 1 - u`, in (0, 1]
    v = shlo.SubtractOp(B.const(1.0, acc, sizes), uniform(B, sizes, dtype)).result
    # The log is `-eps / 2` for `v >= 1 - eps / 2`.
    eps = torch.finfo(dtype).eps / 2
    top = compare_values(v, B.const(1.0 - eps, acc, sizes), 'GE', acc)
    log = shlo.SelectOp(top, B.const(-eps, acc, sizes), shlo.LogOp(v).result).result
    return shlo.MulOp(B.const(-1.0 / rate, acc, sizes), log).result


@lowers_random(torch.ops.aten.exponential.default)
def exponential(B, node, x, rate=1.0, **kwargs):
    sizes, dtype = B.out(node)
    return B.convert(exponential_values(B, sizes, dtype, rate), dtype)


@lowers_random(torch.ops.aten.geometric.default)
def geometric(B, node, x, p, **kwargs):
    sizes, dtype = B.out(node)
    if not dtype.is_floating_point:
        # ATen's `geometric_distribution<double>`: `ceil(log(u) / log1p(-p))` in f64
        f64 = torch.float64
        log = shlo.LogOp(uniform(B, sizes, f64)).result
        v = shlo.DivOp(log, B.const(math.log1p(-p), f64, sizes)).result
        return B.convert(shlo.CeilOp(v).result, dtype)
    acc = opmath(dtype)
    # The reference's `floor(log1p(-u) / log1p(-p)) + 1`
    v = shlo.DivOp(
        shlo.Log1pOp(shlo.NegOp(uniform(B, sizes, dtype)).result).result,
        B.const(math.log1p(-p), acc, sizes),
    ).result
    v = shlo.AddOp(shlo.FloorOp(v).result, B.const(1.0, acc, sizes)).result
    return B.convert(v, dtype)


@lowers_random(torch.ops.aten.cauchy.default)
def cauchy(B, node, x, median=0.0, sigma=1.0, **kwargs):
    sizes, dtype = B.out(node)
    acc = opmath(dtype)
    # `median + sigma * tan(pi * (u - 0.5))`
    u = shlo.SubtractOp(uniform(B, sizes, dtype), B.const(0.5, acc, sizes)).result
    t = shlo.TanOp(shlo.MulOp(B.const(math.pi, acc, sizes), u).result).result
    return B.convert(affine(B, t, sigma, median, sizes, acc), dtype)


@lowers_random(torch.ops.aten.bernoulli.p, torch.ops.aten.bernoulli.Tensor)
def bernoulli(B, node, x, p, **kwargs):
    sizes, dtype = B.out(node)
    f32 = torch.float32
    # `rand(f32) < p`, as decomposed for `bernoulli.default`, in the promoted dtype
    promoted = f32 if not isinstance(p, torch.fx.Node) else torch.promote_types(f32, B.dtype(p))
    u = B.convert(uniform(B, sizes, f32), promoted)
    return B.convert(compare_values(u, B.operand(p, sizes, promoted), 'LT', promoted), dtype)


@lowers_random(torch.ops.aten.native_dropout.default)
def native_dropout(B, node, x, p, train):
    sizes, dtype = B.out(node, 0)
    if not train or p == 0:
        return B.v(x), B.const(True, torch.bool, sizes)
    return dropout(B, B.v(x), p, dtype)


@lowers_random(torch.ops.aten.rrelu_with_noise_functional.default)
def rrelu(B, node, x, noise, lower=0.125, upper=1.0 / 3.0, training=False, **kwargs):
    sizes, dtype = B.out(node, 0)
    acc = opmath(dtype)
    v = B.convert(B.v(x), acc)
    if not training:
        # `leaky_relu` with slope `(lower + upper) / 2`, and `noise` returned unchanged
        slope = shlo.MulOp(v, B.const((lower + upper) / 2, acc, sizes)).result
        pos = compare_values(v, B.const(0, acc, sizes), 'GT', acc)
        return B.convert(shlo.SelectOp(pos, v, slope).result, dtype), B.v(noise)
    # ATen's `_rrelu_with_noise_train`: `x * r` where `x <= 0`
    r = affine(B, uniform(B, sizes, dtype), upper - lower, lower, sizes, acc)
    neg = compare_values(v, B.const(0, acc, sizes), 'LE', acc)
    out = shlo.SelectOp(neg, shlo.MulOp(v, r).result, v).result
    r = shlo.SelectOp(neg, r, B.const(1, acc, sizes)).result
    return B.convert(out, dtype), B.convert(r, B.dtype(noise))


@lowers(
    torch.ops.aten._philox_key_split.default,
    torch.ops.aten._philox_key_fold_in.default,
    torch.ops.aten._philox_key_fold_in.Tensor,
    torch.ops.aten._philox_normal.default,
    torch.ops.aten._philox_uniform.default,
)
def philox(B, node, *args, **kwargs):
    raise NotImplementedError(
        f'{node.target} is not supported: PyTorch implements the Philox key stream only in its '
        'kernels, so there is no decomposition to lower.'
    )
