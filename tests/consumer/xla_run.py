"""Running `@main` as a StableHLO consumer does: the consumer passes, then XLA CPU, with PyTorch
tensors passed as NumPy arrays.
"""

import math

import jax
import ml_dtypes
import numpy as np
import torch
from jax._src.interpreters.mlir import make_ir_context
from jax.extend.backend import get_backend, get_compile_options
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import func
from jax.extend.mlir.dialects import stablehlo as shlo
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jaxlib.mlir import passmanager
from jaxlib.mlir._mlir_libs import _stablehlo

from tests.consumer import bounded_dynamism, legalize_collectives, legalize_ragged_dot

# The dialect prefixes allowed in an exported module
DIALECTS = ('builtin.', 'func.', 'stablehlo.', 'chlo.')
# Dtypes that NumPy lacks, and their ml_dtypes equivalents
ML_DTYPES = {
    torch.bfloat16: ml_dtypes.bfloat16,
    torch.float8_e4m3fn: ml_dtypes.float8_e4m3fn,
    torch.float8_e5m2: ml_dtypes.float8_e5m2,
    torch.float8_e4m3fnuz: ml_dtypes.float8_e4m3fnuz,
    torch.float8_e5m2fnuz: ml_dtypes.float8_e5m2fnuz,
    torch.float8_e8m0fnu: ml_dtypes.float8_e8m0fnu,
}
# The PyTorch integer dtype of each itemsize of an equivalent
INTS = {1: torch.int8, 2: torch.int16}

jax.config.update('jax_platforms', 'cpu')
jax.config.update('jax_enable_x64', True)


def to_np(t):
    """`t` as a NumPy array, each fp4 byte as two values on a new last dimension, low nibble first."""
    t = t.detach().resolve_conj().resolve_neg().contiguous().cpu()
    if t.dtype == torch.float4_e2m1fn_x2:
        b = t.view(torch.uint8).numpy()
        return np.stack([b & 15, b >> 4], -1).view(ml_dtypes.float4_e2m1fn)
    if t.dtype in ML_DTYPES:
        return t.view(INTS[t.dtype.itemsize]).numpy().view(ML_DTYPES[t.dtype])
    return t.numpy()


def from_np(a):
    """NumPy array `a` as a PyTorch tensor, with unpacked fp4 packed back into bytes."""
    a = np.asarray(a)
    if a.dtype == ml_dtypes.float4_e2m1fn:
        b = a.view(np.uint8)
        return torch.from_numpy(b[..., 0] | b[..., 1] << 4).view(torch.float4_e2m1fn_x2)
    for dtype, equivalent in ML_DTYPES.items():
        if a.dtype == equivalent:
            return torch.from_numpy(a.view(f'i{a.itemsize}').copy()).view(dtype)
    return torch.from_numpy(a.copy())


def sized(module):
    """Make `@main` of `module` also return the size of each dynamic dimension of its results, and
    return the index of each such size, per result."""
    main = module.body.operations[0]
    ret = list(main.regions[0].blocks[0].operations)[-1]
    outs, places = list(ret.operands), []
    with ir.InsertionPoint(ret):
        for v in list(outs):
            dims = ir.RankedTensorType(v.type).shape
            places.append([None] * len(dims))
            for d, s in enumerate(dims):
                if s == ir.ShapedType.get_dynamic_size():
                    places[-1][d] = len(outs)
                    outs.append(shlo.GetDimensionSizeOp(v, d).result)
        func.ReturnOp(outs)
    ret.erase()
    inputs = ir.FunctionType(ir.TypeAttr(main.attributes['function_type']).value).inputs
    type_ = ir.FunctionType.get(inputs, [v.type for v in outs])
    main.attributes['function_type'] = ir.TypeAttr.get(type_)
    return places


def refine(module, shapes):
    """Refine the arguments of `@main` to `shapes`, and propagate the static sizes through the module."""
    main = next(
        f for f in module.body.operations if ir.StringAttr(f.attributes['sym_name']).value == 'main'
    )
    args = main.regions[0].blocks[0].arguments
    arg_types = [
        ir.RankedTensorType.get(list(s), ir.RankedTensorType(a.type).element_type)
        for a, s in zip(args, shapes, strict=True)
    ]
    _stablehlo.register_stablehlo_passes()
    types = ','.join(map(str, arg_types))
    pipeline = f'stablehlo-refine-arguments{{types={types}}},stablehlo-refine-shapes'
    passmanager.PassManager.parse(f'builtin.module({pipeline})').run(module.operation)


def xla_run(text, arrays, replicas=1):
    """Run `@main` of `text` through the consumer passes, then on `replicas` XLA CPU devices.

    Each replica takes all of `arrays`. Returns replica 0's results, each dynamic one trimmed to its
    size.
    """
    with make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(text)
        found = set()
        module.operation.walk(lambda op: found.add(op.operation.name) or ir.WalkResult.ADVANCE)
        stray = sorted(n for n in found if not n.startswith(DIALECTS))
        assert not stray, f'ops outside the builtin, func, stablehlo, and chlo dialects: {stray}'
        legalize_ragged_dot.run(module)
        refine(module, [a.shape for a in arrays])
        bounded_dynamism.run(module)
        legalize_collectives.run(module)
        places = sized(module)
        text = str(module)
    client = get_backend('cpu')
    devs = client.devices()[:replicas]
    exe = client.compile_and_load(text, devs, get_compile_options(replicas, 1))
    # Each replica takes every array whole.
    every = NamedSharding(Mesh(devs, ('replica',)), PartitionSpec())
    results = exe.execute_sharded([jax.device_put(a, every) for a in arrays])
    outs = [np.asarray(o[0]) for o in results.disassemble_into_single_device_arrays()]
    # A dynamic result is padded to its bound, its elements first.
    shapes = [
        [n if p is None else int(outs[p]) for n, p in zip(o.shape, at)]
        for o, at in zip(outs, places)
    ]
    return [o.reshape(-1)[: math.prod(s)].reshape(s) for o, s in zip(outs, shapes)]
