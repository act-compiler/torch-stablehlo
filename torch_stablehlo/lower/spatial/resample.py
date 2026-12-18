"""Resampling: slices at constant source indices."""

import numpy as np

from ...dtypes import I64
from ..index.gather import rows_at
from ..values import array


def pick(B, v, dim, idx):
    """`v` at constant indices `idx` along `dim`."""
    return rows_at(B, v, array(np.asarray(idx, dtype=np.int64)[:, None], I64), dim)
