"""`stablehlo.compare` with the comparison type of a PyTorch dtype."""

from jax.extend.mlir.dialects import stablehlo as shlo

from .dtypes import NONNEGATIVE


def compare_values(x, y, direction, dtype, kind=None):
    """`x direction y`, with comparison type `kind` if given, else that of `dtype`."""
    if kind is None:
        kind = (
            'FLOAT'
            if dtype.is_floating_point or dtype.is_complex
            else 'UNSIGNED'
            if dtype in NONNEGATIVE
            else 'SIGNED'
        )
    direction = shlo.ComparisonDirectionAttr.get(direction)
    return shlo.CompareOp(x, y, direction, compare_type=shlo.ComparisonTypeAttr.get(kind)).result
