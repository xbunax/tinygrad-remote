# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (no external deps for core)
python3 -m pip install -e .
python3 -m pip install -e '.[testing]'   # full test deps
python3 -m pip install -e '.[linting]'  # lint/type deps

# Run tests
python3 -m pytest test/                          # full suite
python3 -m pytest test/unit/                     # unit tests only
python3 test/backend/test_ops.py                 # ops tests
python3 -m pytest test/test_tiny.py              # tiny smoke tests
python3 -m pytest test/backend/test_ops.py -k "test_add"  # single test

# Lint / type check
python3 -m ruff check .
python3 -m mypy

# Debug execution
DEBUG=3 python3 -c "..."   # show fused kernels
DEBUG=4 python3 -c "..."   # show generated code
```

## Architecture

tinygrad is a lazy tensor library with an end-to-end compiler. The execution flow is:

**Tensor API → UOp IR → Scheduling → Codegen → Renderer → Runtime**

- `tinygrad/tensor.py` — The user-facing `Tensor` class. All ops are lazy; they build a UOp graph rather than executing immediately.
- `tinygrad/uop/` — The intermediate representation. `UOp` nodes are the core IR used throughout the compiler pipeline.
- `tinygrad/gradient.py` — Autodiff implemented at the IR level (like JAX), not at the tensor op level.
- `tinygrad/schedule/` — Walks the UOp graph and decides which ops to fuse into kernels.
- `tinygrad/codegen/` — Lowers scheduled kernels to backend-specific IR, with optimization passes.
- `tinygrad/renderer/` — Emits actual source code (CUDA C, Metal MSL, WGSL, etc.) from the lowered IR.
- `tinygrad/runtime/` — Device-specific execution: allocates buffers, compiles, and launches kernels. Backends: CPU, CUDA (NV), Metal, AMD, OpenCL, QCOM, WebGPU.
- `tinygrad/engine/` — JIT (`TinyJit`) captures and replays kernel sequences; also handles realization and graph execution.
- `tinygrad/nn/` — Layers, optimizers, datasets built on top of `Tensor`.
- `tinygrad/device.py` — Device abstraction and buffer management.
- `tinygrad/helpers.py` — Shared utilities used across the codebase.

`extra/` is not part of the core library and is excluded from ruff/mypy.

## Code style

- 2-space indentation, 150-char line limit (enforced by ruff).
- Requires Python 3.11+.
- `ruff` is the linter; `ruff format` is explicitly disabled (`exclude = ["*"]`) — do not auto-format.
- mypy runs on `tinygrad/` only; `extra/` is skipped.
- Prioritize readability over cleverness. No code golf.
- All speedups must be benchmarked before merging.
- Keep PRs small — large/complex PRs won't be reviewed.
