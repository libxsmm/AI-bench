"""Tests for AI Bench harness with focus on backend selection and mocked execution."""

import os
from pathlib import Path
import tempfile
from unittest import mock
import weakref

import pytest
import torch
import torch._inductor.config as inductor_config

from ai_bench.harness import core as ai_hc
from ai_bench.harness import runner
from ai_bench.harness import testing
from ai_bench.harness.testing import timer


class TestBackendEnum:
    """Tests for Backend enum."""

    def test_backend_values(self):
        """Test that backend enum has expected values."""
        assert ai_hc.Backend.PYTORCH == "pytorch"
        assert ai_hc.Backend.PYTORCH_COMPILE == "pytorch-compile"
        assert ai_hc.Backend.TRITON == "triton"
        assert ai_hc.Backend.CUTILE == "cutile"
        assert ai_hc.Backend.HELION == "helion"
        assert ai_hc.Backend.MLIR == "mlir"
        assert ai_hc.Backend.HELION_MLIR == "helion-mlir"
        assert ai_hc.Backend.GLUON == "gluon"
        assert ai_hc.Backend.SYCL == "sycl"

    def test_backend_iteration(self):
        """Test that all backends can be iterated."""
        backends = list(ai_hc.Backend)
        assert len(backends) == 9
        assert ai_hc.Backend.PYTORCH in backends
        assert ai_hc.Backend.PYTORCH_COMPILE in backends
        assert ai_hc.Backend.TRITON in backends
        assert ai_hc.Backend.CUTILE in backends
        assert ai_hc.Backend.HELION in backends
        assert ai_hc.Backend.MLIR in backends
        assert ai_hc.Backend.HELION_MLIR in backends
        assert ai_hc.Backend.GLUON in backends
        assert ai_hc.Backend.SYCL in backends

    def test_backend_from_string(self):
        """Test creating backend from string."""
        assert ai_hc.Backend("pytorch") == ai_hc.Backend.PYTORCH
        assert ai_hc.Backend("pytorch-compile") == ai_hc.Backend.PYTORCH_COMPILE
        assert ai_hc.Backend("triton") == ai_hc.Backend.TRITON
        assert ai_hc.Backend("cutile") == ai_hc.Backend.CUTILE
        assert ai_hc.Backend("helion") == ai_hc.Backend.HELION
        assert ai_hc.Backend("mlir") == ai_hc.Backend.MLIR
        assert ai_hc.Backend("helion-mlir") == ai_hc.Backend.HELION_MLIR
        assert ai_hc.Backend("gluon") == ai_hc.Backend.GLUON
        assert ai_hc.Backend("sycl") == ai_hc.Backend.SYCL

    def test_backend_invalid_string(self):
        """Test that invalid string raises error."""
        with pytest.raises(ValueError):
            ai_hc.Backend("invalid")


class TestSpecFunctions:
    """Tests for spec parsing functions."""

    def test_get_inputs(self):
        """Test input tensor generation."""
        variant = {
            ai_hc.VKey.PARAMS: ["A", "B"],
            ai_hc.VKey.DIMS: {"N": 64},
        }
        inputs = {
            "A": {ai_hc.InKey.SHAPE: ["N", "N"], ai_hc.InKey.TYPE: "float32"},
            "B": {ai_hc.InKey.SHAPE: ["N", "N"], ai_hc.InKey.TYPE: "float32"},
        }

        tensors = ai_hc.get_inputs(variant, inputs, device=torch.device("cpu"))

        assert len(tensors) == 2
        assert tensors[0].shape == (64, 64)
        assert tensors[1].shape == (64, 64)
        assert tensors[0].dtype == torch.float32

    def test_get_inputs_float16(self):
        """Test input tensor generation with float16."""
        variant = {
            ai_hc.VKey.PARAMS: ["X"],
            ai_hc.VKey.DIMS: {"B": 4, "S": 128, "H": 256},
        }
        inputs = {
            "X": {ai_hc.InKey.SHAPE: ["B", "S", "H"], ai_hc.InKey.TYPE: "float16"},
        }

        tensors = ai_hc.get_inputs(variant, inputs, device=torch.device("cpu"))

        assert len(tensors) == 1
        assert tensors[0].shape == (4, 128, 256)
        assert tensors[0].dtype == torch.float16

    def test_get_inits(self):
        """Test initialization value extraction."""
        variant = {
            ai_hc.VKey.DIMS: {"N": 256, "H": 512},
        }
        inits = [
            {ai_hc.InitKey.DIM: "N"},
            {ai_hc.InitKey.DIM: "H"},
        ]

        init_vals = ai_hc.get_inits(variant, inits)

        assert init_vals == [256, 512]

    def test_get_inits_empty(self):
        """Test initialization with empty inits."""
        variant = {ai_hc.VKey.DIMS: {"N": 256}}
        inits = []

        init_vals = ai_hc.get_inits(variant, inits)

        assert init_vals == []

    def test_get_variant_torch_dtype(self):
        """Test variant dtype extraction."""
        variant_with_dtype = {ai_hc.VKey.TYPE: "float16"}
        variant_without_dtype = {ai_hc.VKey.DIMS: {"N": 64}}

        assert ai_hc.get_variant_torch_dtype(variant_with_dtype) == torch.float16
        assert ai_hc.get_variant_torch_dtype(variant_without_dtype) is None

    def test_get_flop_numeric(self):
        """Test FLOP extraction with numeric value."""
        variant = {ai_hc.VKey.FLOP: 1000000}

        assert ai_hc.get_flop(variant) == 1000000

    def test_get_flop_formula(self):
        """Test FLOP extraction with formula."""
        variant = {
            ai_hc.VKey.DIMS: {"M": 64, "N": 64, "K": 64},
            ai_hc.VKey.FLOP: "2*M*N*K",
        }

        flop = ai_hc.get_flop(variant)

        assert flop == 2 * 64 * 64 * 64

    def test_get_flop_formula_with_list_dims(self):
        """Test FLOP extraction with list-valued dims and indexing."""
        variant = {
            ai_hc.VKey.DIMS: {
                "BATCH": 128,
                "IN_SIZE": 2048,
                "LAYER_SIZES": [4096, 512],
                "OUT_SIZE": 1024,
            },
            ai_hc.VKey.FLOP: "2*BATCH*adjacent_prod_sum(IN_SIZE, LAYER_SIZES, OUT_SIZE)",
        }

        flop = ai_hc.get_flop(variant)

        assert flop == 2 * 128 * (2048 * 4096 + 4096 * 512 + 512 * 1024)

    def test_get_flop_missing(self):
        """Test FLOP extraction when missing."""
        variant = {ai_hc.VKey.DIMS: {"N": 64}}

        assert ai_hc.get_flop(variant) is None

    def test_get_mem_bytes_numeric(self):
        """Test memory bytes extraction with numeric value."""
        variant = {ai_hc.VKey.MEM_BYTES: 16384}

        assert ai_hc.get_mem_bytes(variant) == 16384

    def test_get_mem_bytes_formula(self):
        """Test memory bytes extraction with formula."""
        variant = {
            ai_hc.VKey.DIMS: {"M": 16, "N": 32, "K": 64},
            ai_hc.VKey.MEM_BYTES: "(M*K + K*N + M*N) * 2",
        }

        mem_bytes = ai_hc.get_mem_bytes(variant)

        assert mem_bytes == (16 * 64 + 64 * 32 + 16 * 32) * 2

    def test_get_mem_bytes_missing(self):
        """Test memory bytes extraction when missing."""
        variant = {ai_hc.VKey.DIMS: {"N": 64}}

        assert ai_hc.get_mem_bytes(variant) is None


class TestKernelBenchRunnerInit:
    """Tests for KernelBenchRunner initialization."""

    @mock.patch("os.path.isdir", return_value=True)
    def test_dtype_filters_expanded_variants(self, mock_isdir):
        """Test dtype filtering happens after dimension expansion."""
        spec = {
            ai_hc.SpecKey.V_CI: [
                {
                    ai_hc.VKey.TYPE: "float32",
                    ai_hc.VKey.DIMS: [{"N": 8}, {"N": 16}],
                },
                {
                    ai_hc.VKey.TYPE: "int64",
                    ai_hc.VKey.DIMS: {"N": 32},
                },
            ]
        }
        kb_runner = runner.KernelBenchRunner(dtype="float32")

        variants = kb_runner.get_spec_variants(spec)

        assert [variant[ai_hc.VKey.DIMS]["N"] for variant in variants] == [8, 16]
        assert all(variant[ai_hc.VKey.TYPE] == "float32" for variant in variants)

    @mock.patch("os.path.isdir", return_value=True)
    def test_dtype_filter_defaults_to_all_variants(self, mock_isdir):
        """Test omitting dtype preserves variants of every dtype."""
        spec = {
            ai_hc.SpecKey.V_CI: [
                {ai_hc.VKey.TYPE: "float32", ai_hc.VKey.DIMS: {"N": 8}},
                {ai_hc.VKey.TYPE: "int64", ai_hc.VKey.DIMS: {"N": 16}},
            ]
        }
        kb_runner = runner.KernelBenchRunner()

        variants = kb_runner.get_spec_variants(spec)

        assert [variant[ai_hc.VKey.TYPE] for variant in variants] == [
            "float32",
            "int64",
        ]

    @mock.patch("os.path.isdir")
    def test_init_pytorch_backend(self, mock_isdir):
        """Test runner initialization with PyTorch backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.PYTORCH,
        )

        assert kb_runner.backend == ai_hc.Backend.PYTORCH
        assert "KernelBench" in str(kb_runner.kernels)
        assert "triton" not in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_pytorch_compile_backend(self, mock_isdir):
        """Test runner initialization with PyTorch compile backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.PYTORCH_COMPILE,
        )

        assert kb_runner.backend == ai_hc.Backend.PYTORCH_COMPILE
        assert "KernelBench" in str(kb_runner.kernels)
        assert "triton" not in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_triton_backend(self, mock_isdir):
        """Test runner initialization with Triton backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.TRITON,
        )

        assert kb_runner.backend == ai_hc.Backend.TRITON
        assert "triton" in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_cutile_backend(self, mock_isdir):
        """Test runner initialization with CuTile backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.CUTILE,
        )

        assert kb_runner.backend == ai_hc.Backend.CUTILE
        assert "cutile" in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_helion_backend(self, mock_isdir):
        """Test runner initialization with Helion backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.HELION,
        )

        assert kb_runner.backend == ai_hc.Backend.HELION
        assert "helion" in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_mlir_backend(self, mock_isdir):
        """Test runner initialization with MLIR backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.MLIR,
        )

        assert kb_runner.backend == ai_hc.Backend.MLIR
        assert "mlir" in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_helion_mlir_backend(self, mock_isdir):
        """Test runner initialization with Helion-MLIR backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.HELION_MLIR,
        )

        assert kb_runner.backend == ai_hc.Backend.HELION_MLIR
        assert "helion_mlir" in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_gluon_backend(self, mock_isdir):
        """Test runner initialization with Gluon backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.GLUON,
        )

        assert kb_runner.backend == ai_hc.Backend.GLUON
        assert "gluon" in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_sycl_backend(self, mock_isdir):
        """Test runner initialization with SYCL backend."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=ai_hc.SpecKey.V_CI,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.SYCL,
        )

        assert kb_runner.backend == ai_hc.Backend.SYCL
        assert "sycl" in str(kb_runner.kernels)

    @mock.patch("os.path.isdir")
    def test_init_missing_kernels_dir(self, mock_isdir):
        """Test runner raises error when kernels directory is missing."""
        mock_isdir.return_value = False

        with pytest.raises(ValueError, match="Missing kernels directory"):
            runner.KernelBenchRunner(
                backend=ai_hc.Backend.PYTORCH,
            )

    @mock.patch("os.path.isdir")
    def test_init_cpu_warmup_rep(self, mock_isdir):
        """Test CPU warmup and rep settings."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            device=torch.device("cpu"),
            backend=ai_hc.Backend.PYTORCH,
        )

        assert kb_runner.warmup == 5
        assert kb_runner.rep == 20

    @mock.patch("os.path.isdir")
    def test_init_xpu_warmup_rep(self, mock_isdir):
        """Test XPU warmup and rep settings."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            device=torch.device("xpu"),
            backend=ai_hc.Backend.PYTORCH,
        )

        assert kb_runner.warmup == 200
        assert kb_runner.rep == 100

    @mock.patch("os.path.isdir")
    def test_init_cuda_warmup_rep(self, mock_isdir):
        """Test CUDA warmup and rep settings."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            device=torch.device("cuda"),
            backend=ai_hc.Backend.PYTORCH,
        )

        assert kb_runner.warmup == 200
        assert kb_runner.rep == 100

    @mock.patch("os.path.isdir")
    def test_init_warmup_rep_from_env_var(self, mock_isdir):
        """Test warmup and rep settings from environment variables."""
        mock_isdir.return_value = True

        os.environ["AIBENCH_WARMUP"] = "7"
        os.environ["AIBENCH_REP"] = "71"

        kb_runner = runner.KernelBenchRunner(
            device=torch.device("cpu"),
            backend=ai_hc.Backend.PYTORCH,
        )

        assert kb_runner.warmup == 7
        assert kb_runner.rep == 71

    @pytest.mark.parametrize(
        "backend",
        [ai_hc.Backend.PYTORCH, ai_hc.Backend.PYTORCH_COMPILE],
    )
    @mock.patch("os.path.isdir")
    def test_freezing_enabled_for_torch_backends(self, mock_isdir, backend):
        """Test that inductor freezing is enabled for native torch backends."""
        mock_isdir.return_value = True

        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop("TORCHINDUCTOR_FREEZING", None)
            with mock.patch.object(inductor_config, "freezing", False):
                runner.KernelBenchRunner(
                    device=torch.device("cpu"),
                    backend=backend,
                )

                assert inductor_config.freezing is True

    @pytest.mark.parametrize(
        "backend",
        [
            ai_hc.Backend.MLIR,
            ai_hc.Backend.HELION_MLIR,
            ai_hc.Backend.TRITON,
            ai_hc.Backend.CUTILE,
            ai_hc.Backend.HELION,
            ai_hc.Backend.GLUON,
            ai_hc.Backend.SYCL,
        ],
    )
    @mock.patch("os.path.isdir")
    def test_freezing_disabled_for_non_torch_backends(self, mock_isdir, backend):
        """Test that inductor freezing stays disabled for non-torch backends like MLIR."""
        mock_isdir.return_value = True

        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop("TORCHINDUCTOR_FREEZING", None)
            with mock.patch.object(inductor_config, "freezing", False):
                runner.KernelBenchRunner(
                    device=torch.device("cpu"),
                    backend=backend,
                )

                assert inductor_config.freezing is False

    @pytest.mark.parametrize(
        "spec_type, validate_only, expected",
        [
            (ai_hc.SpecKey.V_CI, False, True),
            (ai_hc.SpecKey.V_BENCH_CPU, False, False),
            ("my-variant", False, False),
            ("my-variant", True, True),
            (ai_hc.SpecKey.V_BENCH_CPU, True, True),
        ],
    )
    @mock.patch("os.path.isdir")
    def test_is_validation_run(self, mock_isdir, spec_type, validate_only, expected):
        """Test validation-run detection across spec types and --ci override."""
        mock_isdir.return_value = True

        kb_runner = runner.KernelBenchRunner(
            spec_type=spec_type,
            device=torch.device("cpu"),
            backend=ai_hc.Backend.PYTORCH,
            validate_only=validate_only,
        )

        assert kb_runner.is_validation_run() is expected


class TestKernelBenchRunnerExecution:
    """Tests for KernelBenchRunner execution with mocked kernels."""

    @pytest.fixture
    def temp_dirs(self):
        """Create temporary directories for specs and kernels."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create directory structure.
            specs_dir = tmpdir / "problems" / "specs" / "KernelBench" / "level1"
            pytorch_kernels_dir = (
                tmpdir / "third_party" / "KernelBench" / "KernelBench" / "level1"
            )
            triton_kernels_dir = (
                tmpdir / "backends" / "triton" / "cpu" / "KernelBench" / "level1"
            )
            helion_kernels_dir = (
                tmpdir / "backends" / "helion" / "cpu" / "KernelBench" / "level1"
            )
            helion_mlir_kernels_dir = (
                tmpdir / "backends" / "helion_mlir" / "cpu" / "KernelBench" / "level1"
            )
            mlir_cpu_kernels_dir = (
                tmpdir / "backends" / "mlir" / "cpu" / "KernelBench" / "level1"
            )
            mlir_xpu_kernels_dir = (
                tmpdir / "backends" / "mlir" / "xpu" / "KernelBench" / "level1"
            )
            mlir_cuda_kernels_dir = (
                tmpdir / "backends" / "mlir" / "cuda" / "KernelBench" / "level1"
            )

            specs_dir.mkdir(parents=True)
            pytorch_kernels_dir.mkdir(parents=True)
            triton_kernels_dir.mkdir(parents=True)
            helion_kernels_dir.mkdir(parents=True)
            helion_mlir_kernels_dir.mkdir(parents=True)
            mlir_cpu_kernels_dir.mkdir(parents=True)
            mlir_xpu_kernels_dir.mkdir(parents=True)
            mlir_cuda_kernels_dir.mkdir(parents=True)

            yield {
                "root": tmpdir,
                "specs": specs_dir,
                "pytorch_kernels": pytorch_kernels_dir,
                "triton_kernels": triton_kernels_dir,
                "helion_kernels": helion_kernels_dir,
                "helion_mlir_kernels": helion_mlir_kernels_dir,
                "mlir_cpu_kernels": mlir_cpu_kernels_dir,
                "mlir_xpu_kernels": mlir_xpu_kernels_dir,
                "mlir_cuda_kernels": mlir_cuda_kernels_dir,
            }

    def _create_spec_file(self, specs_dir: Path, filename: str, content: str):
        """Helper to create a spec file."""
        (specs_dir / filename).write_text(content)

    def _create_kernel_file(self, kernels_dir: Path, filename: str, content: str):
        """Helper to create a kernel file."""
        (kernels_dir / filename).write_text(content)

    def test_load_model_success(self, temp_dirs):
        """Test successful model loading."""
        kernel_content = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * x
"""
        self._create_kernel_file(
            temp_dirs["pytorch_kernels"], "test_kernel.py", kernel_content
        )

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                backend=ai_hc.Backend.PYTORCH,
            )
            model_cls = kb_runner.load_model(
                temp_dirs["pytorch_kernels"] / "test_kernel.py"
            )

        assert model_cls is not None
        model = model_cls()
        x = torch.tensor([2.0])
        result = model(x)
        assert torch.allclose(result, torch.tensor([4.0]))

    def test_load_model_missing_file(self, temp_dirs):
        """Test loading non-existent model file."""
        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                backend=ai_hc.Backend.PYTORCH,
            )
            model = kb_runner.load_model(
                temp_dirs["pytorch_kernels"] / "nonexistent.py"
            )

        assert model is None

    def test_load_model_no_model_class(self, temp_dirs):
        """Test loading file without Model class."""
        kernel_content = """
def some_function():
    pass
"""
        self._create_kernel_file(
            temp_dirs["pytorch_kernels"], "no_model.py", kernel_content
        )

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                backend=ai_hc.Backend.PYTORCH,
            )
            model = kb_runner.load_model(temp_dirs["pytorch_kernels"] / "no_model.py")

        assert model is None

    def test_run_kernels_ci_validation(self, temp_dirs):
        """Test CI validation run with mocked kernel."""
        spec_content = """
inputs:
  X:
    shape: [N]
    dtype: float32
ci:
  - params: [X]
    dims:
      N: 8
"""
        kernel_content = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.called = False

    def forward(self, x):
        return x * 2
"""
        self._create_spec_file(temp_dirs["specs"], "square.yaml", spec_content)
        self._create_kernel_file(
            temp_dirs["pytorch_kernels"], "square.py", kernel_content
        )

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
            )
            # Should not raise any exceptions.
            kb_runner.run_kernels()

    def test_run_kernels_sorts_specs_naturally(self, temp_dirs):
        """Test natural ordering across numeric components and separators."""
        filenames = [
            "53-last.yaml",
            "2_kernel_100.yaml",
            "11.eleventh.yaml",
            "2_kernel_20.yaml",
            "1_first.yaml",
        ]
        for filename in filenames:
            self._create_spec_file(temp_dirs["specs"], filename, "")

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
            )
            with mock.patch.object(
                kb_runner, "run_kernel_spec", return_value=None
            ) as mock_run_kernel_spec:
                kb_runner.run_kernels()

        actual_order = [
            call.args[1].name for call in mock_run_kernel_spec.call_args_list
        ]
        assert actual_order == [
            "1_first.yaml",
            "2_kernel_20.yaml",
            "2_kernel_100.yaml",
            "11.eleventh.yaml",
            "53-last.yaml",
        ]

    def test_validate_only_skips_benchmark(self, temp_dirs):
        """Test that validate_only forces validation, skipping benchmarking."""
        spec_content = """
inputs:
  X:
    shape: [N]
    dtype: float32
bench-cpu:
  - params: [X]
    dims:
      N: 8
    flop: N
    mem_bytes: N * 4
"""
        kernel_content = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * 2
"""
        self._create_spec_file(temp_dirs["specs"], "double.yaml", spec_content)
        self._create_kernel_file(
            temp_dirs["pytorch_kernels"], "double.py", kernel_content
        )

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_BENCH_CPU,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
                validate_only=True,
            )
            with mock.patch.object(kb_runner, "benchmark_model") as mock_bench:
                kb_runner.run_kernels()

            mock_bench.assert_not_called()

    def test_bench_spec_benchmarks_without_validate_only(self, temp_dirs):
        """Test that a bench spec benchmarks when validate_only is not set."""
        spec_content = """
inputs:
  X:
    shape: [N]
    dtype: float32
bench-cpu:
  - params: [X]
    dims:
      N: 8
    flop: N
    mem_bytes: N * 4
"""
        kernel_content = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * 2
"""
        self._create_spec_file(temp_dirs["specs"], "double.yaml", spec_content)
        self._create_kernel_file(
            temp_dirs["pytorch_kernels"], "double.py", kernel_content
        )

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_BENCH_CPU,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
                validate_only=False,
            )
            with mock.patch.object(kb_runner, "benchmark_model") as mock_bench:
                kb_runner.run_kernels()

            mock_bench.assert_called()

    def test_run_kernels_different_backends(self, temp_dirs):
        """Test running same spec with different backends."""
        spec_content = """
inputs:
  A:
    shape: [N, N]
    dtype: float32
ci:
  - params: [A]
    dims:
      N: 4
"""
        pytorch_kernel = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backend = "pytorch"

    def forward(self, x):
        return x @ x  # PyTorch matmul
"""
        triton_kernel = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backend = "triton"

    def forward(self, x):
        # Simulated Triton kernel (same result for testing).
        return x @ x
"""
        helion_kernel = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backend = "helion"

    def forward(self, x):
        # Simulated Helion kernel (same result for testing).
        return x @ x
"""
        mlir_kernel = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backend = "mlir"

    def forward(self, x):
        # Simulated MLIR kernel (same result for testing).
        return x @ x
"""
        self._create_spec_file(temp_dirs["specs"], "matmul.yaml", spec_content)
        self._create_kernel_file(
            temp_dirs["pytorch_kernels"], "matmul.py", pytorch_kernel
        )
        self._create_kernel_file(
            temp_dirs["triton_kernels"], "matmul.py", triton_kernel
        )
        self._create_kernel_file(
            temp_dirs["helion_kernels"], "matmul.py", helion_kernel
        )
        self._create_kernel_file(
            temp_dirs["mlir_cpu_kernels"], "matmul.py", mlir_kernel
        )
        self._create_kernel_file(
            temp_dirs["mlir_xpu_kernels"], "matmul.py", mlir_kernel
        )

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            # Run with PyTorch backend.
            pytorch_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
            )
            assert pytorch_runner.backend == ai_hc.Backend.PYTORCH

            # Run with PyTorch compile backend.
            pytorch_compile_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH_COMPILE,
            )
            assert pytorch_compile_runner.backend == ai_hc.Backend.PYTORCH_COMPILE

            # Run with Triton backend.
            triton_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.TRITON,
            )
            assert triton_runner.backend == ai_hc.Backend.TRITON

            # Run with Helion backend.
            helion_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.HELION,
            )
            assert helion_runner.backend == ai_hc.Backend.HELION

            # Run with MLIR backend with CPU.
            mlir_cpu_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.MLIR,
            )
            assert mlir_cpu_runner.backend == ai_hc.Backend.MLIR

            # Run with MLIR backend with XPU.
            mlir_xpu_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("xpu"),
                backend=ai_hc.Backend.MLIR,
            )
            assert mlir_xpu_runner.backend == ai_hc.Backend.MLIR

            # Verify they use different kernel directories.
            assert "KernelBench" in str(pytorch_runner.kernels)
            assert "triton" not in str(pytorch_runner.kernels)
            assert "triton" in str(triton_runner.kernels)
            assert "helion" in str(helion_runner.kernels)
            assert "mlir/cpu" in str(mlir_cpu_runner.kernels)
            assert "mlir/xpu" in str(mlir_xpu_runner.kernels)

    def test_run_kernel_spec_mlir_cpu_uses_cpu_backend(self, temp_dirs):
        """Test MLIR CPU execution uses the CPU backend wrapper."""
        spec_content = """
inputs:
  X:
    shape: [N]
    dtype: bfloat16
ci:
  - params: [X]
    dims:
      N: 8
    dtype: bfloat16
"""
        kernel_content = """
import torch

class Model(torch.nn.Module):
    mlir_pipeline = "default"

    def forward(self, x):
        return x
"""
        self._create_spec_file(temp_dirs["specs"], "mlir_cpu.yaml", spec_content)
        self._create_kernel_file(
            temp_dirs["mlir_cpu_kernels"], "mlir_cpu.py", kernel_content
        )

        fake_mlir = mock.MagicMock()
        fake_mlir.get_cpu_compile_fn.return_value = "cpu-compile-fn"
        fake_mlir.cpu_backend.return_value = "cpu-backend"

        class FakeModel:
            mlir_pipeline = "default"

            def __init__(self):
                self.compile = mock.Mock()

            def __call__(self, *args):
                return args

        with (
            mock.patch(
                "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
            ),
            mock.patch.dict("sys.modules", {"ai_bench.mlir": fake_mlir}),
            mock.patch(
                "ai_bench.harness.core.get_inputs", return_value=[torch.tensor([1])]
            ),
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.MLIR,
            )
            fake_model = FakeModel()
            with mock.patch.object(kb_runner, "init_model", return_value=fake_model):
                kb_runner.run_kernel_spec(
                    temp_dirs["mlir_cpu_kernels"] / "mlir_cpu.py",
                    temp_dirs["specs"] / "mlir_cpu.yaml",
                )

        fake_mlir.get_cpu_compile_fn.assert_called_once_with(
            pipeline="default", dtype="bfloat16"
        )
        fake_mlir.cpu_backend.assert_called_once_with("cpu-compile-fn")
        fake_mlir.get_xpu_compile_fn.assert_not_called()
        fake_mlir.gpu_backend.assert_not_called()
        fake_model.compile.assert_called_once_with(dynamic=False, backend="cpu-backend")

    def test_run_kernel_spec_mlir_xpu_uses_gpu_backend(self, temp_dirs):
        """Test MLIR XPU execution uses the GPU backend wrapper."""
        spec_content = """
inputs:
  X:
    shape: [N]
    dtype: bfloat16
ci:
  - params: [X]
    dims:
      N: 8
    dtype: bfloat16
"""
        kernel_content = """
import torch

class Model(torch.nn.Module):
    mlir_pipeline = "matmul"

    def forward(self, x):
        return x
"""
        self._create_spec_file(temp_dirs["specs"], "mlir_xpu.yaml", spec_content)
        self._create_kernel_file(
            temp_dirs["mlir_xpu_kernels"], "mlir_xpu.py", kernel_content
        )

        fake_mlir = mock.MagicMock()
        fake_mlir.get_cpu_compile_fn.return_value = "cpu-compile-fn"
        fake_mlir.cpu_backend.return_value = "cpu-backend"
        fake_mlir.get_xpu_compile_fn.return_value = "xpu-compile-fn"
        fake_mlir.gpu_backend.return_value = "xpu-backend"

        class FakeModel:
            mlir_pipeline = "matmul"

            def __init__(self):
                self.compile = mock.Mock()

            def __call__(self, *args):
                return args

        with (
            mock.patch(
                "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
            ),
            mock.patch.dict("sys.modules", {"ai_bench.mlir": fake_mlir}),
            mock.patch(
                "ai_bench.harness.core.get_inputs", return_value=[torch.tensor([1])]
            ),
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("xpu"),
                backend=ai_hc.Backend.MLIR,
            )
            fake_model = FakeModel()
            with mock.patch.object(kb_runner, "init_model", return_value=fake_model):
                kb_runner.run_kernel_spec(
                    temp_dirs["mlir_xpu_kernels"] / "mlir_xpu.py",
                    temp_dirs["specs"] / "mlir_xpu.yaml",
                )

        fake_mlir.get_cpu_compile_fn.assert_not_called()
        fake_mlir.cpu_backend.assert_not_called()
        fake_mlir.get_xpu_compile_fn.assert_called_once_with(
            pipeline="matmul", pipeline_parameters=None, dtype="bfloat16"
        )
        fake_mlir.gpu_backend.assert_called_once_with(
            "xpu-compile-fn", device=torch.device("xpu")
        )
        fake_model.compile.assert_called_once_with(dynamic=False, backend="xpu-backend")

    def test_xpu_pipeline_lookup_uses_xegpu_descriptors(self):
        """Test XPU compile helper resolves the packaged xegpu matmul pipeline."""
        pytest.importorskip("lighthouse")
        from ai_bench.mlir import pipeline as ai_mlir_pipeline

        pipeline_file = ai_mlir_pipeline._select_pipeline_file(
            pipeline="matmul",
            dtype="bfloat16",
            base_path=Path("tmp/nonexistent-mlir-schedules"),
            device_type="xpu",
        )

        assert pipeline_file.endswith("xegpu/matmul/bf16.yaml")

    def test_run_kernels_with_inits(self, temp_dirs):
        """Test running kernel that requires initialization parameters."""
        spec_content = """
inputs:
  X:
    shape: [B, H]
    dtype: float32
inits:
  - dim: H
ci:
  - params: [X]
    dims:
      B: 2
      H: 16
"""
        kernel_content = """
import torch

class Model(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        return x * self.weight
"""
        self._create_spec_file(temp_dirs["specs"], "weighted.yaml", spec_content)
        self._create_kernel_file(
            temp_dirs["pytorch_kernels"], "weighted.py", kernel_content
        )

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
            )
            # Should initialize model with hidden_size=16.
            kb_runner.run_kernels()

    def test_spec_without_kernel(self, temp_dirs):
        """Test spec without a kernel."""
        spec_content = """
inputs:
  X:
    shape: [B, H]
    dtype: float32
inits:
  - dim: H
ci:
  - params: [X]
    dims:
      B: 2
      H: 16
"""
        self._create_spec_file(temp_dirs["specs"], "spec.yaml", spec_content)

        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=temp_dirs["root"]
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
            )
            # Should run without errors.
            # When a spec has no corresponding kernel,
            # this case is simply skipped.
            kb_runner.run_kernels()


class TestTimerFunctions:
    """Tests for timing functions."""

    def test_time_cpu_basic(self):
        """Test CPU timing with simple function."""

        def simple_fn(x):
            return x * 2

        x = torch.randn(100)
        stats = testing.time_cpu(simple_fn, (x,), warmup=2, rep=5)

        assert isinstance(stats.mean, float)
        assert 0 < stats.min <= stats.median <= stats.max
        assert stats.min <= stats.mean <= stats.max
        assert stats.std >= 0
        assert stats.rel_std == pytest.approx(stats.std / stats.mean)

    def test_time_cpu_consistency(self):
        """Test that CPU timing is reasonably consistent."""

        def sleep_fn(x):
            # Do some work.
            for _ in range(100):
                x = x * 1.0001
            return x

        x = torch.randn(1000)
        times = [
            testing.time_cpu(sleep_fn, (x,), warmup=2, rep=10).mean for _ in range(3)
        ]

        # Times should be within 10x of each other (very loose bound).
        assert max(times) / min(times) < 10

    @pytest.mark.parametrize(
        "shape, permutation, use_profiler, out_kib, n_sets",
        [
            ((1024, 256), (1, 0), True, 256, 5),
            ((1024, 256), (1, 0), True, None, 5),
            ((16, 32, 32, 16), (0, 3, 1, 2), True, 1024, 3),
            ((32, 16, 512), (2, 0, 1), False, 3072, 2),
        ],
    )
    def test_time_cpu_rotates_inputs(
        self, monkeypatch, shape, permutation, use_profiler, out_kib, n_sets
    ):
        """Input copies preserve values, strides, aliases and round-robin order."""
        if not use_profiler:

            def no_kineto(*args, **kwargs):
                raise RuntimeError("Kineto unavailable")

            monkeypatch.setattr(timer, "profile", no_kineto)

        calls = []

        def fn(x, repeated):
            assert x is repeated
            calls.append(x)
            if out_kib is None:
                return torch.empty(64, 64, dtype=torch.float32)[:60, :37]
            return torch.empty(out_kib * 256)

        # 1 MiB view of a 2 MiB storage, including channels-last layouts.
        x = torch.randn(512 * 1024)[: 256 * 1024].reshape(shape).permute(permutation)
        rep = 2 * n_sets + 1
        testing.time_cpu(fn, (x, x), warmup=2, rep=rep, cache_size_mib=4)

        # Sizing, then priming, then warmup on the original input, then timing.
        untimed = calls[:1] + calls[1 + n_sets : 3 + n_sets]
        rotated = calls[1 : 1 + n_sets] + calls[3 + n_sets :]
        assert all(t is x for t in untimed)
        n_calls = n_sets + rep
        assert len(rotated) == n_calls
        assert [t is x for t in rotated] == [
            (i + 1) % n_sets == 0 for i in range(n_calls)
        ]
        assert [id(t) for t in rotated] == [
            id(rotated[i % n_sets]) for i in range(n_calls)
        ]
        copies = rotated[: n_sets - 1]
        assert len({t.data_ptr() for t in copies} | {x.data_ptr()}) == n_sets
        for copy in copies:
            assert copy.stride() == x.stride()
            assert torch.equal(copy, x)

    def test_time_cpu_rotation_fallback_continues_cursor(self, monkeypatch):
        class FailingProfiler:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                raise RuntimeError("Kineto unavailable on exit")

        monkeypatch.setattr(timer, "profile", lambda **kwargs: FailingProfiler())
        calls = []

        def fn(value):
            calls.append(value.data_ptr())
            return value + 1

        testing.time_cpu(
            fn, (torch.ones(256 * 1024),), warmup=0, rep=4, cache_size_mib=4
        )
        rotated = calls[1:]
        assert len(rotated) == 11
        assert rotated == [rotated[index % 3] for index in range(11)]

    def test_time_cpu_rotation_disabled(self):
        """Disabled rotation uses the original inputs."""
        calls = []

        def fn(x):
            calls.append(x)
            return x + 1

        x = torch.randn(100)
        testing.time_cpu(fn, (x,), warmup=2, rep=5)

        assert len(calls) == 8
        assert all(t is x for t in calls)

    @pytest.mark.parametrize("cache_size_mib, alive", [(0, 0), (4, 2)])
    def test_time_cpu_output_lifetime(self, cache_size_mib, alive):
        """Outputs stay alive until their input set is reused."""
        outputs = []
        alive_counts = []

        def fn(x):
            alive_counts.append(sum(ref() is not None for ref in outputs))
            out = torch.empty_like(x)
            outputs.append(weakref.ref(out))
            return out

        # Three 1 MiB input/output pairs, with two outputs retained during calls.
        x = torch.randn(256 * 1024)
        testing.time_cpu(fn, (x,), warmup=1, rep=6, cache_size_mib=cache_size_mib)

        assert alive_counts[-6:] == [alive] * 6

    def test_time_cpu_pooled_outputs_rotate(self, monkeypatch):
        """Single-output allocations recycle the released ring slot."""
        pool = pytest.importorskip("shared_cpu_utils.output_pool")
        monkeypatch.setattr(pool, "_max_bytes", pool.DEFAULT_MAX_BYTES)
        ptrs = []

        def fn(x):
            out = pool.empty(x.shape, dtype=x.dtype, device=x.device)
            ptrs.append(out.data_ptr())
            return out

        # Three sets of 4 MiB inputs and outputs.
        x = torch.randn(1024 * 1024)
        rep = 6
        testing.time_cpu(fn, (x,), warmup=1, rep=rep, cache_size_mib=16)

        # Priming and timed outputs share the same address cycle.
        assert len(ptrs) == 1 + 3 + 1 + rep  # sizing, priming, warmup, timing
        rotated = ptrs[1:4] + ptrs[5:]
        assert len(set(rotated)) == 3
        assert rotated == [rotated[i % 3] for i in range(3 + rep)]

    def test_time_dispatcher(self):
        """Test time() dispatches to correct function based on device."""

        def simple_fn(x):
            return x + 1

        x = torch.randn(100)

        # CPU should work.
        stats = testing.time(
            simple_fn, (x,), warmup=2, rep=5, device=torch.device("cpu")
        )
        assert stats.mean > 0

        # None device should default to CPU.
        stats = testing.time(simple_fn, (x,), warmup=2, rep=5, device=None)
        assert stats.mean > 0

    def test_time_unsupported_device(self):
        """Test that unsupported device raises error."""

        def simple_fn(x):
            return x

        x = torch.randn(100)

        with pytest.raises(ValueError, match="Unsupported device"):
            testing.time(simple_fn, (x,), device=torch.device("mps"))


class TestEquations:
    """Tests for equation evaluation."""

    def test_eval_eq_simple(self):
        """Test simple arithmetic."""
        from ai_bench.utils import eval_eq

        assert eval_eq("2 + 3") == 5
        assert eval_eq("10 - 4") == 6
        assert eval_eq("6 * 7") == 42
        assert eval_eq("20 / 4") == 5

    def test_eval_eq_complex(self):
        """Test complex expressions."""
        from ai_bench.utils import eval_eq

        assert eval_eq("2 * 64 * 64 * 64") == 2 * 64 * 64 * 64
        assert eval_eq("(10 + 5) * 2") == 30
        assert eval_eq("2 ** 10") == 1024

    def test_eval_eq_with_variables_and_subscript(self):
        """Test expressions using variable bindings and list indexing."""
        from ai_bench.utils import eval_eq

        assert eval_eq(
            "2*BATCH*(IN_SIZE*LAYER_SIZES[0] + LAYER_SIZES[1])",
            {"BATCH": 4, "IN_SIZE": 32, "LAYER_SIZES": [16, 8]},
        ) == 2 * 4 * (32 * 16 + 8)

    def test_eval_eq_with_adjacent_prod_sum(self):
        """Test helper calls for parameterized width sequences."""
        from ai_bench.utils import eval_eq

        assert eval_eq(
            "2*BATCH*adjacent_prod_sum(IN_SIZE, LAYER_SIZES, OUT_SIZE)",
            {"BATCH": 8, "IN_SIZE": 64, "LAYER_SIZES": [8] * 16, "OUT_SIZE": 64},
        ) == 2 * 8 * (64 * 8 + 15 * (8 * 8) + 8 * 64)

    def test_eval_eq_with_adjacent_prod_sum_mixed_args(self):
        """Test helper accepts mixed scalar and list arguments."""
        from ai_bench.utils import eval_eq

        assert eval_eq("adjacent_prod_sum(4, [5, 6], 7)") == 4 * 5 + 5 * 6 + 6 * 7

    def test_eval_eq_negative(self):
        """Test negative numbers."""
        from ai_bench.utils import eval_eq

        assert eval_eq("-5") == -5
        assert eval_eq("-5 + 10") == 5

    def test_eval_eq_invalid(self):
        """Test invalid expressions raise errors."""
        from ai_bench.utils import eval_eq

        # SyntaxError for invalid Python syntax.
        with pytest.raises(SyntaxError):
            eval_eq("import os")

        # TypeError for unsupported operations (e.g., function calls).
        with pytest.raises(TypeError):
            eval_eq("abs(-5)")

        with pytest.raises(TypeError):
            eval_eq("obj.method()", {"obj": 1})

        with pytest.raises(NameError):
            eval_eq("M + N", {"M": 1})


class TestIntegration:
    """Integration tests combining multiple components."""

    @pytest.fixture
    def integration_setup(self):
        """Set up a complete test environment."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create full directory structure.
            specs_dir = tmpdir / "problems" / "specs" / "KernelBench" / "level1"
            pytorch_dir = (
                tmpdir / "third_party" / "KernelBench" / "KernelBench" / "level1"
            )
            triton_dir = (
                tmpdir / "backends" / "triton" / "cpu" / "KernelBench" / "level1"
            )
            helion_dir = (
                tmpdir / "backends" / "helion" / "cpu" / "KernelBench" / "level1"
            )
            mlir_dir = tmpdir / "backends" / "mlir" / "cpu" / "KernelBench" / "level1"

            specs_dir.mkdir(parents=True)
            pytorch_dir.mkdir(parents=True)
            triton_dir.mkdir(parents=True)
            helion_dir.mkdir(parents=True)
            mlir_dir.mkdir(parents=True)

            # Create spec.
            spec = """
inputs:
  A:
    shape: [M, K]
    dtype: float32
  B:
    shape: [K, N]
    dtype: float32
ci:
  - params: [A, B]
    dims:
      M: 8
      K: 8
      N: 8
bench-cpu:
  - params: [A, B]
    dims:
      M: 32
      K: 32
      N: 32
    flop: 2*M*N*K
    mem_bytes: "(M*K + K*N + M*N) * 4"
"""
            (specs_dir / "matmul.yaml").write_text(spec)

            # Create PyTorch kernel.
            pytorch_kernel = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return torch.matmul(A, B)
"""
            (pytorch_dir / "matmul.py").write_text(pytorch_kernel)

            # Create Triton kernel (mocked - same behavior).
            triton_kernel = '''
import torch

class Model(torch.nn.Module):
    """Mocked Triton kernel with same interface."""
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        # In real usage, this would be a Triton kernel.
        return torch.matmul(A, B)
'''
            (triton_dir / "matmul.py").write_text(triton_kernel)

            # Create Helion kernel (mocked - same behavior).
            helion_kernel = '''
import torch

class Model(torch.nn.Module):
    """Mocked Helion kernel with same interface."""
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        # In real usage, this would be a Helion kernel.
        return torch.matmul(A, B)
'''
            (helion_dir / "matmul.py").write_text(helion_kernel)

            # Create MLIR kernel (mocked - same behavior).
            mlir_kernel = '''
import torch

class Model(torch.nn.Module):
    """Mocked MLIR kernel with same interface."""
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        # In real usage, this would be a MLIR kernel.
        return torch.matmul(A, B)
'''
            (mlir_dir / "matmul.py").write_text(mlir_kernel)

            yield tmpdir

    def test_full_ci_pipeline_pytorch(self, integration_setup):
        """Test complete CI pipeline with PyTorch backend."""
        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=integration_setup
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
            )
            kb_runner.run_kernels()

    def test_full_ci_pipeline_pytorch_compile(self, integration_setup):
        """Test complete CI pipeline with PyTorch compile backend."""
        # Mock triton_key() to avoid file I/O hangs with xpu dependencies.
        # When torch.compile uses inductor, triton_hash_with_backend() calls triton_key()
        # to hash the libtriton binary. With xpu deps, reading this file hangs for >60s
        # due to environment conflicts. We bypass this by mocking to return a constant.
        with mock.patch(
            "torch._inductor.runtime.triton_compat.triton_key"
        ) as mock_triton_key:
            mock_triton_key.return_value = "mocked-triton-key"
            with mock.patch(
                "ai_bench.utils.finder.project_root", return_value=integration_setup
            ):
                kb_runner = runner.KernelBenchRunner(
                    spec_type=ai_hc.SpecKey.V_CI,
                    device=torch.device("cpu"),
                    backend=ai_hc.Backend.PYTORCH_COMPILE,
                )
                kb_runner.run_kernels()

    def test_full_ci_pipeline_triton(self, integration_setup):
        """Test complete CI pipeline with Triton backend."""
        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=integration_setup
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.TRITON,
            )
            kb_runner.run_kernels()

    def test_full_ci_pipeline_helion(self, integration_setup):
        """Test complete CI pipeline with Helion backend."""
        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=integration_setup
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.HELION,
            )
            kb_runner.run_kernels()

    def test_full_ci_pipeline_mlir(self, integration_setup):
        """Test complete CI pipeline with MLIR backend."""
        import ai_bench

        fake_mlir = mock.MagicMock()
        fake_mlir.cpu_backend.return_value = "eager"
        # Two patches are required:
        # 1. sys.modules["ai_bench.mlir"] — for `import ai_bench.mlir as ai_mlir`
        #    when the module is NOT yet loaded.
        # 2. ai_bench.mlir attribute — for the IMPORT_FROM bytecode which does
        #    getattr(ai_bench, "mlir") instead of a sys.modules lookup when the
        #    module was already imported by an earlier test.
        with (
            mock.patch(
                "ai_bench.utils.finder.project_root", return_value=integration_setup
            ),
            mock.patch.dict("sys.modules", {"ai_bench.mlir": fake_mlir}),
            mock.patch.object(ai_bench, "mlir", fake_mlir, create=True),
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.MLIR,
            )
            kb_runner.run_kernels()

    def test_full_bench_pipeline(self, integration_setup):
        """Test complete benchmark pipeline."""
        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=integration_setup
        ):
            kb_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_BENCH_CPU,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
            )
            kb_runner.run_kernels()

    def test_backend_produces_same_results(self, integration_setup):
        """Test that both backends produce same numerical results."""
        with mock.patch(
            "ai_bench.utils.finder.project_root", return_value=integration_setup
        ):
            # Load both kernels.
            pytorch_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.PYTORCH,
            )
            triton_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.TRITON,
            )
            helion_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.HELION,
            )
            mlir_runner = runner.KernelBenchRunner(
                spec_type=ai_hc.SpecKey.V_CI,
                device=torch.device("cpu"),
                backend=ai_hc.Backend.MLIR,
            )

            pytorch_model_cls = pytorch_runner.load_model(
                integration_setup
                / "third_party"
                / "KernelBench"
                / "KernelBench"
                / "level1"
                / "matmul.py"
            )
            triton_model_cls = triton_runner.load_model(
                integration_setup
                / "backends"
                / "triton"
                / "cpu"
                / "KernelBench"
                / "level1"
                / "matmul.py"
            )
            helion_model_cls = helion_runner.load_model(
                integration_setup
                / "backends"
                / "helion"
                / "cpu"
                / "KernelBench"
                / "level1"
                / "matmul.py"
            )
            mlir_model_cls = mlir_runner.load_model(
                integration_setup
                / "backends"
                / "mlir"
                / "cpu"
                / "KernelBench"
                / "level1"
                / "matmul.py"
            )

            pytorch_model = pytorch_model_cls()
            triton_model = triton_model_cls()
            helion_model = helion_model_cls()
            mlir_model = mlir_model_cls()

            # Create deterministic inputs.
            torch.manual_seed(42)
            A = torch.randn(8, 8)
            B = torch.randn(8, 8)

            pytorch_result = pytorch_model(A, B)
            triton_result = triton_model(A, B)
            helion_result = helion_model(A, B)
            mlir_model = mlir_model(A, B)

            assert torch.allclose(pytorch_result, triton_result)
            assert torch.allclose(pytorch_result, helion_result)
            assert torch.allclose(pytorch_result, mlir_model)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
