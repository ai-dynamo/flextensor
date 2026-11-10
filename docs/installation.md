<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Installation

## Requirements

- Python 3.11 or higher
- PyTorch 2.5 or higher (with CUDA support)
- CUDA-capable GPU

Python 3.14 requires PyTorch 2.10 or higher.

Shared memory (SHM) is not supported on Windows. The `posix-ipc` dependency is
skipped on Windows; keep `shm_enabled=False` (the default) and do not use
`SharedOffloadSession` there.

## Install from Package

FlexTensor is available on PyPI. Use the following command to install:

```bash
pip install flextensor
```

## Install from Source

Clone the repository and install with:

```bash
git clone https://github.com/ai-dynamo/flextensor.git
cd flextensor
pip install .
```

## Optional Lossless Compression

**Experimental:** CPU-ANS offloading requires a compatible Linux CUDA environment
and one pinned nvCOMP variant. See the [validation limits](how-to/lossless-compression.md#validation-limits)
before deploying it. Choose **one** extra for your CUDA stack:

```bash
# CUDA 12
pip install 'flextensor[compression-cu12]'
# OR CUDA 13
pip install 'flextensor[compression]'
```

For a source checkout, use `'.[compression-cu12]'` or `'.[compression]'` instead.
These install `nvidia-libnvcomp-cu12==6.0.0.12` or
`nvidia-libnvcomp-cu13==6.0.0.12`, respectively.
Do not install both: the nvCOMP wheels share library paths, so initialization rejects
co-installation. The separate `nvidia-nvcomp-*` Python integration is not required.
Select a compatible CUDA-enabled PyTorch build separately. The extras do not switch
PyTorch's CUDA build.

CPU-ANS also requires the compatible Triton provided by your PyTorch installation
or container. The extras do not install Triton separately: some containers ship it
as `pytorch-triton`, and adding the `triton` distribution can overwrite the same
Python module and break `torch.compile`. Do not install or upgrade Triton
independently. For custom PyTorch builds, provide a compatible Triton build.

Install into a new environment when testing rather than changing an existing
serving stack blindly. See
[Use lossless CPU-ANS offloading](how-to/lossless-compression.md) for configuration
and validation limits. Ordinary raw offloading does not require this extra.

The nvCOMP wheels are not part of FlexTensor and are governed by the NVIDIA nvCOMP
Software Development Kit License Agreement, not by the Apache License 2.0. Review
those terms before installing either extra. See
[External Materials](https://github.com/ai-dynamo/flextensor/blob/main/EXTERNAL_MATERIALS.md).

## Development Installation

For development, install with all dependency groups:

```bash
uv venv
uv pip install --group all -e .
```

This requires uv 0.6.7 or newer. If you use pip directly instead, use pip
25.1 or newer for `pip install --group`.

This includes:

- Testing tools (pytest, pytest-cov)
- Pre-commit hooks
- Documentation generation tools (mkdocs, mike)

## Verify Installation

```python
import flextensor
import torch

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"FlexTensor version: {flextensor.__version__}")
```
