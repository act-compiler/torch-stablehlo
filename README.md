# torch-stablehlo: PyTorch to StableHLO Exporter

torch-stablehlo is a Python package that exports a `torch.export.ExportedProgram` as StableHLO MLIR text.
It exports a model's forward pass, and also a full training step with its backward pass and optimizer update.
It is meant for projects that want StableHLO from PyTorch without depending on `torch_xla`.

## Status

- The package `torch_stablehlo` lands in this repository through a series of pull requests, ahead of the first release.
- Docs for installation, usage and the lowered ops arrive with the code.

## Versioning

- A release's tag reads `v<torch major>.<torch minor>.<release>`.
- The first two numbers name the torch version that the release supports.
- The third number counts the releases for that torch version, starting at 0.
- The first release will be `v2.14.0`, for torch 2.14.
  - It will need jax and jaxlib 0.11.2, and Python 3.14 or later.

## License

torch-stablehlo is licensed under the Apache License 2.0.
See `LICENSE` and `NOTICE`.
