# AI-bench: Unified AI Benchmarking Suite

[![Tests](https://github.com/libxsmm/AI-bench/actions/workflows/test.yml/badge.svg)](https://github.com/libxsmm/AI-bench/actions/workflows/test.yml)
[![Lint](https://github.com/libxsmm/AI-bench/actions/workflows/lint.yml/badge.svg)](https://github.com/libxsmm/AI-bench/actions/workflows/lint.yml)
[![KernelBench Perf](https://github.com/libxsmm/AI-bench/actions/workflows/kernel_bench.yml/badge.svg)](https://github.com/libxsmm/AI-bench/actions/workflows/kernel_bench.yml)
![Status](https://img.shields.io/badge/status-beta-yellow)

A benchmarking framework for evaluating AI kernel implementations across multiple backends (PyTorch, Triton, CuTile, Helion, MLIR, Helion-MLIR, Gluon, SYCL) and devices (CPU, XPU, CUDA).

| | PyTorch | Triton | CuTile | Helion | MLIR | Helion-MLIR | Gluon | SYCL |
|:---:|:---|:---|:---|:---|:---|:---|:---|:---|
| **CPU** | ✅ | ✅<sup>1</sup> | ✅<sup>4</sup> | ❌ | ✅<sup>2</sup> | ✅<sup>2, 3</sup> | ❌ | ❌ |
| **XPU** | ✅ | ✅ | ⚠️<sup>4</sup> | ✅ | ✅<sup>2</sup>* | ❌ | ✅ | ✅ |
| **CUDA** | ✅ | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |

✅ - Supported ⚠️ - Partially implemented ❌ - Unsupported

<sup>1</sup> via [triton-lang/triton-cpu](https://github.com/triton-lang/triton-cpu)  
<sup>2</sup> via [llvm/lighthouse](https://github.com/llvm/lighthouse)  
<sup>3</sup> via [libxsmm/helion-mlir-backend](https://github.com/libxsmm/helion-mlir-backend)  
<sup>4</sup> via [libxsmm/cutile-python](https://github.com/libxsmm/cutile-python)


*_NOTE_: MLIR XPU requires **custom** LLVM build with Intel GPU support enabled.  
Override `PYTHONPATH` to point to `mlir_core` packages and ensure LLVM libs can be found.  
See Lighthouse [XeGPU example](https://github.com/llvm/lighthouse/blob/main/examples/xegpu/README.md) for more details.

## Project Docs
* [**Problem Specification Files**](docs/problem_spec.md)

## Installation

The project is using [uv](https://docs.astral.sh/uv/) package manager.

`uv` can be [installed](https://docs.astral.sh/uv/getting-started/installation/) locally using:

```bash
pip install uv
```

The project can be installed with appropriate device and backend extensions using:

```bash
# CPU only
uv sync --extra cpu

# CPU + XPU
uv sync --extra xpu

# CPU + CUDA
uv sync --extra cuda

# CPU + Triton-CPU backend (builds Triton from source)
uv sync --extra cpu --extra triton-cpu

# CPU + CuTile backend (prebuilt wheel; Linux x86-64, CPython 3.12)
uv sync --python 3.12 --extra cutile-cpu

# CPU + CuTile and Triton-CPU backends
uv sync --python 3.12 --extra cutile-cpu --extra triton-cpu

# XPU + CuTile helpers (also requires an XPU-capable cuTile build, see below)
uv sync --python 3.12 --extra xpu --extra cutile-xpu

# CPU + MLIR backend
uv sync --extra cpu --extra mlir

# CPU + Helion-MLIR backend
uv sync --extra cpu --extra helion-mlir
```

### CuTile CPU installation and runtime

The `cutile-cpu` extra installs the prebuilt wheel from the
[CuTile CPU release](https://github.com/libxsmm/cutile-python/releases/tag/cpu-1).
It requires CPython 3.12 on Linux x86-64. CuTile and LLVM/MLIR are not built
from source, and no NVIDIA GPU, driver, or CUDA Toolkit is required. The wheel
includes the CPU compiler, so runtime use does not need `tileir-to-mlir`,
separate LLVM/MLIR executables, or a `TILEIR_TO_MLIR` setting. The host must
provide GCC's OpenMP runtime (`libgomp.so.1`).

```bash
ai-bench-compare --backends cutile --variant bench-cpu \
  --problem level1/1_Square_matrix_multiplication_
```

Triton-specific environment variables are not needed for `--backends cutile`.
Use `MLIR_ENABLE_DUMP=1` (without a leading underscore) for TileIR lowering
dumps, and `CUDA_TILE_CACHE_DIR=off` to disable CuTile's disk cache.

### CuTile XPU installation and runtime

CuTile XPU support is experimental and requires an XPU-capable build of
`cuda-tile` and the Intel GPU runtime. Follow the [XPU build guide](https://github.com/libxsmm/cutile-python/blob/xpu/backends/xpu/README.md)
to build the compiler, then install that build into the AI-bench environment
after syncing the `xpu` and `cutile-xpu` extras. For example, install a wheel
built for XPU with:

```bash
uv pip install --python .venv/bin/python --no-deps /path/to/xpu/cuda_tile-*.whl
uv run --no-sync ai-bench --xpu --cutile
```

The CPU wheel in the default package feed does not provide the XPU compiler.
A regular `uv sync` may remove the separately installed compiler; use
`uv sync --inexact` to preserve it. The XPU CI script does this automatically.

Selected kernel launches use `prefetch="auto"` with a prefetch-enabled cuTile
XPU build. cuTile times candidates on the first launch of each specialization
and reuses the selected policy across processes when its disk cache is enabled.
Set `CUTILE_XPU_PREFETCH=off` to force the stock pipeline, or set
`CUTILE_XPU_PREFETCH_REPORT=1` to show the selected policy.

## Usage

### Command Line Interface

After installation, the `ai-bench` command is available:

```bash
# Show help
ai-bench --help

# PyTorch on CPU (default)
ai-bench

# Triton on CPU
ai-bench --triton

# CuTile on CPU
ai-bench --cutile

# MLIR on CPU
ai-bench --mlir

# Helion-MLIR on CPU
ai-bench --helion-mlir

# PyTorch on XPU
ai-bench --xpu

# PyTorch on CUDA GPU
ai-bench --cuda

# PyTorch compile on XPU
ai-bench --xpu --torch-compile

# Triton on XPU
ai-bench --xpu --triton

# Helion on XPU
ai-bench --xpu --helion

# Gluon on XPU
ai-bench --xpu --gluon

# SYCL on XPU (requires env setup, see below)
ai-bench --xpu --sycl

# Benchmark mode (with timing)
ai-bench --xpu --bench

# Benchmark a custom spec variant
ai-bench --variant custom-variant

# Validate a custom spec variant without benchmarking
ai-bench --variant custom-variant --ci

# Run only float32 variants
ai-bench --bench --dtype float32

# Log results to CSV
ai-bench --xpu --bench --csv results.csv --note "baseline run"

# Run a single kernel with a problem specification
ai-bench --kernel /path/to/kernel.py /path/to/spec.yaml

# Run a single kernel with a problem specification on XPU
ai-bench --kernel /path/to/kernel.py /path/to/spec.yaml --xpu
```

Using `ai-bench-compare` command, KernelBench performance can be compared across multiple backends:

```bash
# Show help
ai-bench-compare --help

# Comparison for the given problem on CPU (default)
ai-bench-compare --problem level1/1_Square_matrix_multiplication_

# Compare PyTorch and Triton backends on XPU
ai-bench-compare --problem level2/99_Matmul_GELU_Softmax --backend pytorch triton --xpu

# Compare PyTorch and CuTile on CPU
ai-bench-compare --problem level1/1_Square_matrix_multiplication_ --backends pytorch cutile

# Compare only bfloat16 variants
ai-bench-compare --problem level1/1_Square_matrix_multiplication_ --dtype bfloat16
```

Optionally, custom CLI autocompletion is available for certain scripts. It can be activated using:
```bash
activate-global-python-argcomplete --user
```

### As a Library

```python
import ai_bench
import torch

# Create a single kernel benchmark
kernel_runner = ai_bench.KernelRunner(
    spec_type=ai_bench.SpecKey.V_BENCH_CPU,
    device=torch.device("cpu"),
    backend=ai_bench.Backend.PYTORCH,
    flops_unit=ai_bench.FlopsUnit.TFLOPS,
    mem_bw_unit=ai_bench.MemBwUnit.GBS,
)
kernel_runner.run_kernel_spec("path/to/kernel.py", "path/to/spec.yaml")

# Configure paths if running outside project root
ai_bench.configure(
    specs_dir="/path/to/specs",
    kernels_dir="/path/to/kernels",
)

# Create KernelBench benchmark runner
kb_runner = ai_bench.KernelBenchRunner(
    spec_type=ai_bench.SpecKey.V_BENCH_GPU,
    device=torch.device("xpu"),
    backend=ai_bench.Backend.PYTORCH,
    flops_unit=ai_bench.FlopsUnit.TFLOPS,
    mem_bw_unit=ai_bench.MemBwUnit.GBS,
    csv_path="results.csv",
)
kb_runner.run_kernels()
```

### CSV Logging

Benchmark results can be logged to a CSV file using the `--csv` option:

```bash
# Log results to CSV
ai-bench --xpu --triton --bench --csv results.csv

# Add a note to identify the run
ai-bench --xpu --triton --bench --csv results.csv --note "BMG card test"
```

The CSV file includes the following columns:

- `kernel_name`: Name of the kernel
- `kernel_type`: Backend used (pytorch/triton)
- `problem_level`: KernelBench problem level
- `flops`: Number of floating-point operations
- `flops_val`: Computed FLOPS value
- `flops_unit`: FLOPS unit (GFLOPS/TFLOPS)
- `flops_note`: FLOPS measurement annotation (see 'Notes legend')
- `mem_bytes`: Number of memory bytes transferred - input reads + output writes
- `mem_bw_val`: Computed memory bandwidth value
- `mem_bw_unit`: Memory bandwidth unit (MB/s or GB/s)
- `mem_note`: Memory measurement annotation (see 'Notes legend')
- `time_us`: Mean execution time over all timed iterations in microseconds
- `time_min_us`, `time_max_us`, `time_median_us`, `time_std_us`: Minimum, maximum, median and sample standard deviation of the per-iteration runtimes in microseconds
- `time_rel_std_pct`: Standard deviation relative to the mean in percent
- `input_values`: Input dimensions as JSON
- `dtype`: Variant's data type if specified
- `note`: User-provided note

Additionally, any environment variables prefixed with `AIBENCH_` are automatically captured and included in the CSV output. This is useful for recording system configuration:

```bash
# Set environment variables for tracking
export AIBENCH_CARD="BMG"
export AIBENCH_SYSTEM="TestRig1"
ai-bench --xpu --triton --bench --csv results.csv
```

Notes legend:

- `⚠️`: estimated value, use with caution

### Command Line Options

| Option | Description |
|--------|-------------|
| `--kernel KERNEL_PATH SPEC_PATH` | Run a kernel with a spec (default: KernelBench) |
| `--xpu` | Run on Intel XPU (default: CPU) |
| `--cuda` | Run on Nvidia GPU (default: CPU) |
| `--triton` | Use Triton backend (default: PyTorch eager) |
| `--cutile` | Use CuTile backend (default: PyTorch eager) |
| `--torch-compile` | Use PyTorch compile mode (default: PyTorch eager) |
| `--helion` | Use Helion backend (default: PyTorch eager) |
| `--helion-mlir` | Use Helion-MLIR backend (default: PyTorch eager) |
| `--mlir` | Use MLIR backend (default: PyTorch eager) |
| `--gluon` | Use Gluon backend (default: PyTorch eager) |
| `--sycl` | Use SYCL backend (default: PyTorch eager) |
| `--bench` | Run benchmarks with timing (default: CI validation) |
| `--ci` | Force a single validation run only for any variant |
| `--variant VARIANT` | Run only specified spec `VARIANT` |
| `--dtype DTYPE` | Run only variants with specified `DTYPE` |
| `--gflops` | Report GFLOPS (default: TFLOPS) |
| `--mbs` | Report MB/s (default: GB/s) |
| `--csv PATH` | Log results to specified CSV file |
| `--note TEXT` | Add a note to CSV output for identifying runs |
| `--specs-dir PATH` | Path to specs directory (CLI only) |
| `--kernels-dir PATH` | Path to kernels directory (CLI only) |
| `--triton-kernels-dir PATH` | Path to Triton kernels directory (CLI only) |
| `--cutile-kernels-dir PATH` | Path to CuTile kernels directory (CLI only) |
| `--helion-kernels-dir PATH` | Path to Helion kernels directory (CLI only) |
| `--helion-mlir-kernels-dir PATH` | Path to Helion-MLIR kernels directory (CLI only) |
| `--mlir-kernels-dir PATH` | Path to MLIR kernels directory (CLI only) |
| `--gluon-kernels-dir PATH` | Path to Gluon kernels directory (CLI only) |
| `--sycl-kernels-dir PATH` | Path to SYCL kernels directory (CLI only) |
| `--env-file PATH` | Path to .env file (default: auto-detect) |
| `--no-env` | Disable loading .env config |

## Testing

Run tests with pytest:

```bash
pytest -v
```

## Linting

The project uses `pre-commit` to run various checks automatically.

All checks can be run using:

```bash
pre-commit run -a
```

## SYCL Backend Setup

The SYCL backend compiles and runs C++ CUTLASS kernels via `icpx`. It requires:

1. **Intel oneAPI DPC++ compiler** (`icpx`) — install via [Intel oneAPI Base Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit.html)
2. **Intel GPU drivers** (Level Zero runtime)
3. **sycl-tla headers** — `git clone https://github.com/intel/sycl-tla`

Set the following environment variables before running:

```bash
export AIBENCH_SYCL_COMPILER=icpx
export AIBENCH_SYCL_INCLUDE=/path/to/sycl-tla/include:/path/to/sycl-tla/tools/util/include:/path/to/sycl-tla/examples/common
ai-bench --xpu --sycl --bench
```

A helper script `env/sycl.sh` is provided for convenience:

```bash
export SYCL_TLA_DIR=/path/to/sycl-tla
source env/sycl.sh
ai-bench --xpu --sycl --bench
```

## Config variables

Environment variables used for project configuration:

| Variable | Description |
|----------|-------------|
| `AIBENCH_LOG=INFO\|DEBUG\|...` | Globally overrides logging level |
| `AIBENCH_SPECS_DIR` | Path to specs directory |
| `AIBENCH_KERNELS_DIR` | Path to PyTorch kernels directory |
| `AIBENCH_TRITON_KERNELS_DIR` | Path to Triton kernels directory |
| `AIBENCH_HELION_KERNELS_DIR` | Path to Helion kernels directory |
| `AIBENCH_HELION_MLIR_KERNELS_DIR` | Path to Helion-MLIR kernels directory |
| `AIBENCH_MLIR_KERNELS_DIR` | Path to MLIR kernels directory |
| `AIBENCH_MLIR_SCHEDULES_DIR` | Path to MLIR CPU pipeline schedules (YAML descriptors) directory |
| `AIBENCH_MLIR_LIB_PATH` | Paths to MLIR shared libraries (colon separated) |
| `AIBENCH_MLIR_DUMP` | Dump imported MLIR IR |
| `AIBENCH_MLIR_DUMP_OBJ` | Dump jitted MLIR to an object file |
| `AIBENCH_GLUON_KERNELS_DIR` | Path to Gluon kernels directory |
| `AIBENCH_SYCL_KERNELS_DIR` | Path to SYCL kernels directory |
| `AIBENCH_SYCL_COMPILER` | Path to SYCL compiler (default: `icpx`) |
| `AIBENCH_SYCL_INCLUDE` | Colon-separated include paths for CUTLASS/SYCL headers |
| `AIBENCH_SYCL_FLAGS` | Extra compiler flags (space-separated) |
| `AIBENCH_WARMUP` | Override number of warmup iterations |
| `AIBENCH_REP` | Override number of timed iterations |
| `AIBENCH_CPU_MIN_CACHE_NUKE_MIB` | Minimum memory size (in MiB) for a cache-nuking GEMM between timed iterations on CPU |
| `AIBENCH_GPU_TIMER=wallclock\|events` | GPU timing strategy (default: host `wallclock`) |

## License

MIT License - see [LICENSE](LICENSE) for details.
