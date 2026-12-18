"""Torch dtype constants that the emitter and the lowerings share."""

import operator

import torch

# The dtype of sizes and indices
I64 = torch.int64
# The dtype of LU pivots and `info` results
I32 = torch.int32
# Dtypes whose opmath type and dot accumulation type are f32
F32_ACCUMULATED = (torch.bfloat16, torch.float16)
# Dtypes without negative values: bool and the unsigned integers
NONNEGATIVE = (torch.bool, torch.uint8, torch.uint16, torch.uint32, torch.uint64)
# fp4: two e2m1 values per byte, the first in the low nibble
FP4 = torch.float4_e2m1fn_x2
# The bits dtypes: raw bits without numeric values
BITS = (torch.bits1x8, torch.bits2x4, torch.bits4x2, torch.bits8, torch.bits16)
# Dtypes stored in another dtype or under an assumption: each storage dtype and warning text
STORAGE_DTYPES = {
    torch.complex32: (torch.complex64, 'upcast to complex64'),
    torch.bcomplex32: (torch.complex64, 'upcast to complex64'),
    # One value per byte, as PyTorch stores them
    torch.int2: (torch.int2, 'as i2, values assumed in range'),
    torch.int4: (torch.int4, 'as i4, values assumed in range'),
    torch.uint2: (torch.uint2, 'as ui2, values assumed in range'),
    torch.uint4: (torch.uint4, 'as ui4, values assumed in range'),
    **{
        d: (torch.int8, 'widened to i8, values assumed in range')
        for d in (torch.int1, torch.int3, torch.int5, torch.int6, torch.int7)
    },
    **{
        d: (torch.uint8, 'widened to ui8, values assumed in range')
        for d in (torch.uint1, torch.uint3, torch.uint5, torch.uint6, torch.uint7)
    },
    **{d: (torch.uint8, 'its bits as ui8') for d in BITS if d.itemsize == 1},
    torch.bits16: (torch.uint16, 'its bits as ui16'),
}
# The data movement ops that PyTorch defines for fp4 and the bits dtypes
DATA_MOVEMENT_OPS = (
    operator.getitem,
    torch.ops.aten.alias.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.copy.default,
    torch.ops.aten.t.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.permute.default,
    torch.ops.aten.view.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.select.int,
    torch.ops.aten.cat.default,
    torch.ops.aten.index_select.default,
    torch.ops.aten.where.self,
    torch.ops.aten.view.dtype,
)
# The ops that accept fp4: the data movement ops and the scaled matrix multiplications
FP4_OPS = (
    *DATA_MOVEMENT_OPS,
    torch.ops.aten._scaled_mm.default,
    torch.ops.aten._scaled_mm_v2.default,
    torch.ops.aten._scaled_grouped_mm.default,
    torch.ops.aten._scaled_grouped_mm_v2.default,
)
