"""Stub custom ops: an upstream schema, a fake kernel, and a CUDA kernel that raises."""

import torch


def kernel(*args, **kwargs):
    raise NotImplementedError('This stub op cannot run: only its fake kernel is implemented.')


def define(lib, schema):
    """Define `schema`, an op that returns nothing, as a stub op in `lib`."""
    name = schema.split('(')[0]
    lib.define(schema)
    lib.impl(name, kernel, 'CUDA')
    torch.library.register_fake(f'{lib.ns}::{name}', lambda *a, **kw: None, lib=lib)
