# Custom ops

A custom op is an op outside the `aten` and `prims` namespaces, such as one registered by `torch.library`.
The exporter decomposes each custom op that has no lowering into PyTorch ops.
It warns when it uses a registered decomposition or a custom-op decomposition.
The custom-op decompositions of third-party libraries live in `torch_stablehlo.lower.custom_ops`, one module per library.

## Which definition the exporter uses

- **Precedence**: the exporter takes the first of these definitions that exists:
  - The op's registered `torch._decomp` decomposition.
  - Its Python `CompositeExplicitAutograd` kernel, as [Decompositions](decompositions.md) describes.
  - Its custom-op decomposition, listed below.
- **CIA kernel**: an op with its own `CompositeImplicitAutograd` kernel and no registered decomposition is decomposed by that kernel, as in PyTorch.
  - A registered decomposition takes precedence over the op's own CIA kernel.
- **Warnings**: a `UserWarning` names the registered decomposition's function, or the formula and upstream release of the custom-op decomposition.
- **Excluded**: an op in `LOWER` or `quantized.DECOMPOSITIONS` has its own lowering or decomposition, so none of the above applies.
- **Functional op**: its definition becomes an entry of the decomposition table, which takes precedence over any backend kernel, such as the CUDA kernel.
  - That entry runs after functionalization, so a registered decomposition of a functional op must itself be functional.
- **Mutating op**: its definition replaces the op's CIA kernel while the program is decomposed.
  - The same applies to a functional op with its own CIA kernel that PyTorch cannot preserve, such as one that returns a view of an argument.
- **No definition**: for an op with none of these definitions, `export` raises the missing-lowering `NotImplementedError`, which names both ways to define the op.

## Custom-op decompositions

- **Keys**: a custom-op decomposition is keyed by the op's qualified name, such as `_C::rms_norm`.
- **Writes**: `out <- f` writes `f` into the mutated argument `out` with `copy_`.
  - Every output is computed before any write, as an output may alias an input.
- **Unsupported arguments**: `export` raises `NotImplementedError` for a `weight` of more than one dim for vLLM's `_C::rms_norm` and SGLang's `sgl_kernel::rmsnorm`, as `aten.rms_norm` over the last dim takes a 1-D weight.

| op                                                                                      | definition                                                                                                                        | decomposition                                                                                                                                                                                                                                                                                                     |
| --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `_C::rms_norm`                                                                          | assumption: [vLLM v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/csrc/torch_bindings.cpp)                             | `result <- aten.rms_norm(x, [x.size(-1)], weight, epsilon)` with `x = input`                                                                                                                                                                                                                                      |
| `_C::fused_add_rms_norm`                                                                | assumption: [vLLM v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/csrc/torch_bindings.cpp)                             | `x = input + residual`, `residual <- x`, `input <- aten.rms_norm(x, [x.size(-1)], weight, epsilon)`                                                                                                                                                                                                               |
| `_C::silu_and_mul`, `_C::gelu_and_mul`, `_C::gelu_tanh_and_mul`                         | assumption: [vLLM v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/csrc/torch_bindings.cpp)                             | `out <- act(input[..., :d]) * input[..., d:]` with `d = input.size(-1) // 2` and `act` one of `aten.silu`, `aten.gelu`, or `aten.gelu(approximate='tanh')`; `silu_and_mul` writes `result`                                                                                                                        |
| `_C::rotary_embedding`                                                                  | assumption: [vLLM v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/csrc/torch_bindings.cpp)                             | each `query` and `key` head rotated from element `rope_dim_offset` on by `cos_sin_cache[positions]`, whose rows are cos, then sin, with sin negated if `inverse`: `x * cos - y * sin`, `y * cos + x * sin`, with `x` and `y` the halves if `is_neox`, else the even and odd elements; a `None` key is not written |
| `sgl_kernel::rmsnorm`, `sgl_kernel::fused_add_rmsnorm`                                  | assumption: [SGLang v1.0.0](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/kernels/aot/csrc/common_extension.cc) | as `_C::rms_norm`, writing `output`, and as `_C::fused_add_rms_norm`, with `eps` for `epsilon`; `enable_pdl` does not affect the result                                                                                                                                                                           |
| `sgl_kernel::gemma_rmsnorm`, `sgl_kernel::gemma_fused_add_rmsnorm`                      | assumption: [SGLang v1.0.0](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/kernels/aot/csrc/common_extension.cc) | as the two ops above, with `aten.rms_norm(x.float(), [x.size(-1)], None, eps) * (1 + weight.float())` cast to `x`'s dtype                                                                                                                                                                                         |
| `sgl_kernel::silu_and_mul`, `sgl_kernel::gelu_and_mul`, `sgl_kernel::gelu_tanh_and_mul` | assumption: [SGLang v1.0.0](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/kernels/aot/csrc/common_extension.cc) | as `_C`'s ops, writing `out`                                                                                                                                                                                                                                                                                      |
| `sgl_kernel::rotary_embedding`                                                          | assumption: [SGLang v1.0.0](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/kernels/aot/csrc/common_extension.cc) | as `_C::rotary_embedding` with `rope_dim_offset = 0` and no `inverse`, and `cos_sin_cache` first cast to the query's dtype                                                                                                                                                                                        |
