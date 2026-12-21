"""Rejection samplers, which redraw from `rng_state` in a loop, and their unsupported gradients."""

import torch

from tests.harness import F32, Case, cases, xfail

# Parameters spanning each sampler's branches, 0 among them
RATES = (0.0, 0.5, 3.0, 9.5, 10.0, 30.0, 250.0, 4000.0)
CONCENTRATIONS = (0.0, 0.3, 1.0, 2.5, 40.0)
COUNTS = (0.0, 5.0, 20.0, 100.0, 1000.0, 7.0)
PROBS = (0.3, 0.0, 0.05, 0.6, 0.99, 1.0)


def rows(*values):
    """A factory of one tensor per tuple of `values`, each repeated 8 times."""
    return lambda d: tuple(torch.tensor(v, dtype=d).repeat(8) for v in values)


CASES = [
    Case('poisson', torch.poisson, rows(RATES), F32),
    Case('standard_gamma', torch._standard_gamma, rows(CONCENTRATIONS), F32),
    # No meta kernel, so export runs the CPU kernel.
    Case('binomial', torch.binomial, rows(COUNTS, PROBS), F32),
    # Rows of Dirichlet concentrations, small and large
    Case(
        'sample_dirichlet',
        torch._sample_dirichlet,
        lambda d: (torch.tensor([0.3, 1.0, 2.0, 5.0, 0.5], dtype=d).repeat(8, 1),),
        F32,
    ),
    Case(
        'standard_gamma_grad',
        lambda x: torch.ops.aten._standard_gamma_grad(x, x),
        rows(CONCENTRATIONS[1:]),
        F32,
        xfail(NotImplementedError, 'PyTorch has no decomposition of a sampler gradient'),
    ),
    Case(
        'dirichlet_grad',
        lambda x: torch.ops.aten._dirichlet_grad(x, x, x),
        rows(CONCENTRATIONS[1:]),
        F32,
        xfail(NotImplementedError, 'PyTorch has no decomposition of a sampler gradient'),
    ),
]


test_sampling = cases(CASES)
