"""Special functions, following ATen's kernels, with each kernel loop as a `stablehlo.while`."""

from . import gamma, polynomial, unary  # noqa: F401
