"""Sample frequencies: `rfftfreq` of odd and even lengths, and a complex `fftfreq`."""

import torch

from tests.harness import F32, Case, cases, xfail


def dtype_input(d):
    """A one-element tensor whose dtype `d` each case passes to its factory function."""
    return (torch.zeros(1, dtype=d),)


CASES = [
    Case(
        'rfftfreq',
        lambda x: (torch.fft.rfftfreq(7, 0.3, dtype=x.dtype), torch.fft.rfftfreq(8, dtype=x.dtype)),
        dtype_input,
        F32,
    ),
    Case(
        'fftfreq_complex',
        lambda x: torch.fft.fftfreq(7, dtype=x.dtype),
        dtype_input,
        (torch.complex64,),
        xfail(NotImplementedError, 'ATen has no complex arange'),
    ),
]


test_freq = cases(CASES)
