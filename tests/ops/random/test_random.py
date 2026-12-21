"""Random ops, each drawing from the `rng_state` that `@main` threads, and unsupported ones."""

import torch

from tests.harness import F32, I64_ONLY, Case, cases, randn, xfail

N = 64
U64 = (torch.uint64,)


def zeros(d):
    return (torch.zeros(N, dtype=d),)


def keys(d):
    """A Philox key."""
    return (torch.zeros(2, dtype=d),)


def generator(x):
    """The `.generator` overload of each floating-point random op, with `generator=None`."""
    return (
        torch.ops.aten.rand.generator([N], generator=None, dtype=x.dtype),
        torch.ops.aten.randn.generator([N], generator=None, dtype=x.dtype),
        torch.ops.aten.rand_like.generator(x, generator=None),
        torch.ops.aten.randn_like.generator(x, generator=None),
    )


def generator_int(x):
    """The `.generator` overload of each integer random op, with `generator=None`."""
    return (
        torch.ops.aten.randint.generator(9, [N], generator=None),
        torch.ops.aten.randint.low_generator(-3, 9, [N], generator=None),
        torch.ops.aten.randint_like.generator(x, 9, generator=None),
        torch.ops.aten.randint_like.low_generator_dtype(x, -3, 9, generator=None),
        torch.ops.aten.randperm.generator(N, generator=None),
    )


def full(*values):
    """A factory of one tensor per value in `values`, each holding `N` copies of that value."""
    return lambda d: tuple(torch.full((N,), v, dtype=d) for v in values)


CASES = [
    Case('normal_std', lambda s: torch.normal(1.0, s), full(2.0), F32),
    Case(
        'bernoulli_tensor',
        lambda x, p: torch.ops.aten.bernoulli.Tensor(x, p),
        full(0.0, 0.3),
        F32,
    ),
    Case(
        'rrelu_noise',
        lambda x, n: torch.ops.aten.rrelu_with_noise_functional(x, n, 0.1, 0.3, False),
        lambda d: (randn(N).to(d), torch.ones(N, dtype=d)),
        F32,
    ),
    Case('random_to', lambda x: torch.ops.aten.random.to(x, 7), zeros, I64_ONLY),
    Case(
        'random',
        lambda x: torch.ops.aten.random.default(x),
        zeros,
        (torch.uint8, torch.bool, torch.float32),
    ),
    Case(
        'randperm',
        lambda x: (torch.randperm(1), torch.randperm(7), torch.randperm(N)),
        zeros,
        (torch.float16,),
    ),
    Case('generator', generator, zeros, F32),
    Case('generator_int', generator_int, zeros, I64_ONLY),
    Case(
        'randint_like_tensor',
        lambda x, h: torch.ops.aten.randint_like.Tensor(x, h),
        lambda d: (torch.zeros(N, dtype=d), torch.tensor(9)),
        F32,
    ),
    Case('dropout_eval', lambda x: torch.ops.aten.native_dropout(x, 0.5, False), zeros, F32),
    Case(
        'multinomial_replacement',
        lambda p: torch.multinomial(p, 3, replacement=True),
        lambda d: (randn(4, 8).abs().to(d),),
        F32,
    ),
]
# Random ops that the exporter or `torch.export` rejects
UNSUPPORTED = [
    Case(
        'random_from',
        lambda x: x.clone().random_(2, 9),
        zeros,
        I64_ONLY,
        xfail(
            SyntaxError,
            'torch.export: `from`, the overload name of random_.from, is a Python keyword',
        ),
    ),
    Case(
        'randint_like_tensor_generator',
        lambda x, h: torch.ops.aten.randint_like.Tensor_generator(x, h, generator=None),
        lambda d: (torch.zeros(N, dtype=d), torch.tensor(9)),
        I64_ONLY,
        xfail(
            RuntimeError, 'torch.export: no meta kernel, and the CPU kernel reads the value of high'
        ),
    ),
    Case(
        'generator_object',
        lambda x: torch.rand(N, generator=torch.Generator().manual_seed(0)),
        zeros,
        F32,
        xfail(NotImplementedError, 'a Generator input: StableHLO has no opaque type'),
    ),
    # A complex mean and a real std
    Case(
        'normal_complex_std_scalar',
        lambda m, s: torch.normal(m, 2.0),
        lambda d: (torch.full((N,), 1 - 2j, dtype=d), torch.full((N,), 2.0, dtype=d.to_real())),
        (torch.complex64,),
        xfail(
            TypeError,
            'torch.export: `_refs.normal` promotes std to complex, then compares it with 0',
        ),
    ),
    Case(
        'uniform_float8',
        lambda x: torch.ops.aten.uniform(x.to(torch.float8_e4m3fn)),
        zeros,
        F32,
        xfail(NotImplementedError, 'ATen draws U[0, 1) in no float8 dtype'),
    ),
    Case(
        'philox_key',
        lambda k: torch.ops.aten._philox_key_split(k, 3),
        keys,
        U64,
        xfail(NotImplementedError, 'PyTorch has no decomposition of Philox keys'),
    ),
    Case(
        'philox_key_fold_in',
        lambda k: torch.ops.aten._philox_key_fold_in(k, 3),
        keys,
        U64,
        xfail(NotImplementedError, 'PyTorch has no decomposition of Philox keys'),
    ),
    Case(
        'philox_key_tensor',
        lambda k: torch.ops.aten._philox_key_fold_in.Tensor(k, k[:1]),
        keys,
        U64,
        xfail(NotImplementedError, 'PyTorch has no decomposition of Philox keys'),
    ),
    Case(
        'philox_normal',
        lambda x: torch.ops.aten._philox_normal(x, torch.zeros(2, dtype=torch.uint64)),
        zeros,
        F32,
        xfail(NotImplementedError, 'PyTorch has no decomposition of Philox draws'),
    ),
    Case(
        'philox_uniform',
        lambda x: torch.ops.aten._philox_uniform(x, torch.zeros(2, dtype=torch.uint64)),
        zeros,
        F32,
        xfail(NotImplementedError, 'PyTorch has no decomposition of Philox draws'),
    ),
]


test_random = cases(CASES)
test_random_unsupported = cases(UNSUPPORTED)
