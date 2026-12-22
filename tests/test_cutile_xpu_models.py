"""Torch parity for the cuTile XPU KernelBench models."""

import importlib
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ai_bench.harness import core as ai_hc
from ai_bench.harness.runner import KernelBenchRunner
from ai_bench.harness.runner.benchmark_compare import copy_model_weights
from ai_bench.harness.runner.benchmark_compare import set_all_seeds

pytestmark = pytest.mark.skipif(
    os.environ.get("AI_BENCH_CUTILE_XPU_KERNEL_TESTS") != "1",
    reason="requires cuTile XPU and an XPU device",
)

if os.environ.get("AI_BENCH_CUTILE_XPU_KERNEL_TESTS") == "1":
    from cutile_xpu_utils.elementwise import round_to_dtype
    from cutile_xpu_utils.elementwise import sigmoid
    from cutile_xpu_utils.elementwise import unary

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "backends/cutile/xpu/KernelBench"
DEVICE = torch.device("xpu:0")
MODELS = sorted(
    KERNELS.glob("level*/*.py"),
    key=lambda path: (path.parent.name, int(path.name.split("_", 1)[0])),
)
BF16_MISMATCHES = {
    "level1/97_ScaledDotProductAttention": "Native XPU SDPA rounds some attention weights differently",
    "level3/3_DeepNarrowMLP": "BF16 linear rounding differences compound across 16 hidden layers",
}


def _case(path, spec_type):
    key = str(path.relative_to(KERNELS).with_suffix(""))
    reason = BF16_MISMATCHES.get(key) if spec_type == "mlir-gpu-bench" else None
    if reason is None:
        return pytest.param(key, spec_type)
    return pytest.param(
        key,
        spec_type,
        marks=pytest.mark.xfail(reason=reason, raises=AssertionError, strict=True),
    )


@pytest.mark.parametrize(
    ("key", "spec_type"),
    [
        _case(path, spec_type)
        for path in MODELS
        for spec_type in ("ci", "bench-gpu", "mlir-gpu-bench")
    ],
)
def test_matches_torch(key, spec_type):
    ref_runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.PYTORCH)
    tile_runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    spec = ref_runner.load_spec(ref_runner.specs / f"{key}.yaml")
    if spec_type not in spec:
        pytest.skip(f"no {spec_type} variant")

    ref_module = ref_runner.load_model(ref_runner.kernels / f"{key}.py")
    tile_module = tile_runner.load_model(tile_runner.kernels / f"{key}.py")
    inits = ref_runner.get_spec_inits(spec)
    for variant in ai_hc.expand_variants(spec[spec_type]):
        set_all_seeds(123)
        ref = ref_runner.init_model(ref_module, variant, inits)
        set_all_seeds(123)
        model = tile_runner.init_model(tile_module, variant, inits)
        assert copy_model_weights(ref, model)
        inputs = ai_hc.get_inputs(
            variant, ref_runner.get_spec_inputs(spec), device=DEVICE
        )
        with torch.no_grad():
            expected = ref(*inputs)
            actual = model(*inputs)
        assert actual.shape == expected.shape
        if expected.ndim and expected.numel() > 2**23:
            rows = max(1, 2**23 // expected[0].numel())
            chunks = zip(actual.split(rows), expected.split(rows), strict=True)
        else:
            chunks = [(actual, expected)]
        for actual_chunk, expected_chunk in chunks:
            torch.testing.assert_close(
                actual_chunk,
                expected_chunk,
                rtol=float(ai_hc.get_rtol(variant)),
                atol=float(ai_hc.get_atol(variant)),
                msg=lambda detail: f"{key} {spec_type}: {variant}\n{detail}",
            )


@pytest.mark.parametrize(
    ("name", "reference"),
    [("19_ReLU", torch.relu), ("29_Softplus", torch.nn.functional.softplus)],
    ids=["relu", "softplus"],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("shape", "transpose"),
    [
        ((2, 1024), False),
        ((2051,), False),
        ((2, 1024), True),
        ((768,), False),
        ((0, 3), False),
    ],
)
def test_unary_layouts(name, reference, dtype, shape, transpose):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / f"level1/{name}.py")
    set_all_seeds(123)
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    if transpose:
        x = x.T
    torch.testing.assert_close(model()(x), reference(x))


@pytest.mark.parametrize("name", ["21_Sigmoid", "27_SELU_", "31_ELU"])
def test_packed_bf16_unary_domain(name):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / f"level1/{name}.py")()
    bits = torch.arange(-32768, 32768, device=DEVICE, dtype=torch.int32).to(torch.int16)
    values = bits.view(torch.bfloat16)
    unpaired = values.new_empty(values.numel() + 1)[1:]
    unpaired.copy_(values)
    actual = model(values)
    expected = model(unpaired)
    assert torch.equal(actual.isnan(), expected.isnan())
    valid = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[valid], expected.view(torch.int16)[valid]
    )


@pytest.mark.parametrize(
    ("dtype", "offset", "size", "stride", "use_packed"),
    [
        (torch.bfloat16, 2, 2050, 1, True),
        (torch.bfloat16, 0, 6, 1, True),
        (torch.bfloat16, 1, 2048, 1, False),
        (torch.bfloat16, 0, 2049, 1, False),
        (torch.bfloat16, 0, 2048, 2, False),
        (torch.bfloat16, 0, 0, 1, False),
        (torch.float16, 0, 2048, 1, True),
    ],
)
def test_unary_pairs(dtype, offset, size, stride, use_packed):
    from cutile_xpu_utils import elementwise

    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/21_Sigmoid.py")
    sigmoid = importlib.import_module(model.__module__)._sigmoid
    set_all_seeds(123)
    values = torch.randn(offset + stride * size, device=DEVICE, dtype=dtype)[
        offset::stride
    ]
    assert (elementwise.pairs(values) is not None) == use_packed
    actual = elementwise.unary(values, sigmoid)
    torch.testing.assert_close(actual, torch.sigmoid(values))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("offset", "size", "use_packed"),
    [(0, 2048, True), (2, 2050, True), (1, 2048, False), (0, 2049, False)],
)
def test_relu_packed_dispatch(dtype, offset, size, use_packed):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/19_ReLU.py")
    module = importlib.import_module(model.__module__)
    set_all_seeds(123)
    values = torch.randn(offset + size, device=DEVICE, dtype=dtype)[offset:]
    with patch.object(module, "unary", wraps=module.unary) as fallback:
        actual = model()(values)
    assert fallback.called == (not use_packed)
    assert torch.equal(actual.view(torch.int16), torch.relu(values).view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_relu_packed_16bit_domain(dtype):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/19_ReLU.py")
    bits = torch.arange(-32768, 32768, device=DEVICE, dtype=torch.int32).to(torch.int16)
    values = torch.stack((bits, bits.roll(19973)), dim=1).flatten().view(dtype)
    expected = torch.relu(values)
    actual = model()(values)
    assert torch.equal(actual.isnan(), expected.isnan())
    non_nan = ~expected.isnan()
    assert torch.equal(
        actual[non_nan].view(torch.int16), expected[non_nan].view(torch.int16)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_softplus_16bit_domain(dtype):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/29_Softplus.py")
    values = torch.arange(-32768, 32768, device=DEVICE, dtype=torch.int32)
    values = values.to(torch.int16).view(dtype)
    expected = torch.nn.functional.softplus(values)
    actual = model()(values)
    torch.testing.assert_close(actual, expected, equal_nan=True)
    non_nan = ~expected.isnan()
    actual_bits = actual[non_nan].view(torch.int16).to(torch.int32)
    expected_bits = expected[non_nan].view(torch.int16).to(torch.int32)
    assert (actual_bits - expected_bits).abs().max().item() <= 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("shape", "transpose"),
    [
        ((32, 256), False),
        ((65, 769), False),
        ((2048,), False),
        ((64, 768), True),
        ((768,), False),
        ((0, 768), False),
    ],
)
def test_tanh_layouts(shape, transpose, dtype):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/22_Tanh.py")
    set_all_seeds(123)
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    if transpose:
        x = x.T
    torch.testing.assert_close(model()(x), torch.tanh(x))


def test_unary_strided_vector():
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/22_Tanh.py")
    set_all_seeds(123)
    x = torch.randn(4097, device=DEVICE, dtype=torch.bfloat16)[::2]
    torch.testing.assert_close(model()(x), torch.tanh(x))


@pytest.mark.parametrize(
    ("name", "reference", "low", "high"),
    [
        ("31_ELU", torch.nn.functional.elu, -1.0, 0.0),
        ("27_SELU_", torch.selu, -1.0, 0.0),
    ],
)
def test_fp32_small_magnitude_accuracy(name, reference, low, high):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / f"level1/{name}.py")
    x = torch.linspace(low, high, 1 << 20, device=DEVICE)
    x = torch.cat((x, -torch.logspace(-8, -2, 1 << 16, device=DEVICE)))
    torch.testing.assert_close(model()(x), reference(x), rtol=2e-6, atol=0)


def test_tanh_flat_bf16_domain():
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/22_Tanh.py")
    values = torch.arange(-32768, 32768, device=DEVICE, dtype=torch.int32)
    values = values.to(torch.int16).view(torch.bfloat16)
    expected = torch.tanh(values)
    actual = model()(values)
    assert torch.equal(actual.isnan(), expected.isnan())
    non_nan = ~expected.isnan()
    assert torch.equal(
        actual[non_nan].view(torch.int16), expected[non_nan].view(torch.int16)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_swish_tanh_rounded_domain(dtype):
    import cuda.tile as ct
    from cutile_xpu_utils.elementwise import unary

    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(
        KERNELS / "level2/81_Gemm_Swish_Divide_Clamp_Tanh_Clamp.py"
    )
    module = importlib.import_module(model.__module__)
    polynomial = module._tanh_fp16 if dtype == torch.float16 else module._tanh_bf16

    def reference(value, _dtype, _args):
        return ct.tanh(value)

    def approximate(value, _dtype, _args):
        return polynomial(value)

    values = torch.arange(-32768, 32768, device=DEVICE, dtype=torch.int32)
    values = values.to(torch.int16).view(dtype)
    values = values[(values.abs() <= 1) | values.isnan()]
    expected = unary(values, reference)
    actual = unary(values, approximate)
    assert torch.equal(actual.isnan(), expected.isnan())
    finite = ~expected.isnan()
    assert torch.equal(
        actual[finite].view(torch.int16), expected[finite].view(torch.int16)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("reduction", [16385, 65537])
def test_split_k_matmul_with_padded_operands(dtype, reduction):
    module = importlib.import_module("cutile_xpu_utils.matmul")

    set_all_seeds(123)
    lhs = torch.randint(-3, 4, (19, reduction), device=DEVICE).to(dtype)
    rhs = torch.randint(-3, 4, (37, reduction), device=DEVICE).to(dtype).T
    expected = (lhs.cpu().double() @ rhs.cpu().double()).to(dtype)
    with patch.object(module.ct, "launch", wraps=module.ct.launch) as launch:
        actual = module.matmul(lhs, rhs)
    assert launch.call_args_list[0].args[2] is module._matmul_partials
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_split_k_matmul_bf16_aligned(monkeypatch):
    from cuda.tile._backends.xpu import _detected_chip

    if _detected_chip() != "bmg":
        pytest.skip("requires a Battlemage XPU")
    module = importlib.import_module("cutile_xpu_utils.matmul")
    monkeypatch.setenv("CUTILE_XPU_PREFETCH", "auto")
    monkeypatch.setattr(module, "device_limits", lambda device: (32, 4 << 20))
    set_all_seeds(123)
    lhs = torch.randint(-3, 4, (192, 32768), device=DEVICE).bfloat16()
    rhs = torch.randint(-3, 4, (32768, 256), device=DEVICE).bfloat16()
    expected = (lhs.float() @ rhs.float()).bfloat16()
    negated_rhs = -rhs
    module._split_k_pair.cache_clear()

    with patch.object(module.ct, "launch", wraps=module.ct.launch) as launch:
        actual = module.matmul(lhs, rhs)
        negated = module.matmul(lhs, negated_rhs)

    launch.assert_not_called()
    cache = module._split_k_pair.cache_info()
    assert (cache.misses, cache.hits) == (1, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(negated, -expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("rows", "cols", "depth", "dtype", "transposed", "tiles", "in_bounds"),
    [
        pytest.param(
            512, 1024, 32, torch.bfloat16, False, (8, 256), True, id="one-step"
        ),
        pytest.param(
            512, 1024, 64, torch.bfloat16, False, (16, 512), True, id="two-step"
        ),
        pytest.param(
            512, 768, 64, torch.bfloat16, False, (32, 256), True, id="n-alignment"
        ),
        pytest.param(513, 1024, 32, torch.bfloat16, False, None, False, id="m-tail"),
        pytest.param(
            512, 1024, 32, torch.bfloat16, True, (8, 256), True, id="packed-rhs"
        ),
        pytest.param(512, 1024, 32, torch.float16, False, (32, 256), True, id="fp16"),
    ],
)
def test_short_k_matmul_dispatch(
    monkeypatch, rows, cols, depth, dtype, transposed, tiles, in_bounds
):
    from cuda.tile._backends._custom import current_options
    from cuda.tile._backends.xpu import _detected_chip
    from cuda.tile._backends.xpu import normalize_options

    if _detected_chip() != "bmg":
        pytest.skip("requires a Battlemage XPU")
    module = importlib.import_module("cutile_xpu_utils.matmul")
    monkeypatch.setenv("CUTILE_XPU_PREFETCH", "auto")
    monkeypatch.setattr(module, "device_limits", lambda device: (32, 192 << 10))
    set_all_seeds(123)
    lhs = torch.randint(-3, 4, (rows, depth), device=DEVICE).to(dtype)
    rhs = torch.randint(
        -3, 4, (cols, depth) if transposed else (depth, cols), device=DEVICE
    ).to(dtype)
    if transposed:
        rhs = rhs.T
    expected = (lhs.float() @ rhs.float()).to(dtype)
    launch = module.ct.launch

    def check_launch(stream, grid, kernel, args):
        assert normalize_options(current_options()).assume_in_bounds is in_bounds
        if tiles is not None:
            assert args[5:7] == tiles
        return launch(stream, grid, kernel, args)

    with patch.object(module.ct, "launch", side_effect=check_launch) as launches:
        actual = module.matmul(lhs, rhs)

    launches.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_native_rhs_matmul_fp32():
    from cutile_xpu_utils import matmul

    set_all_seeds(123)
    lhs = torch.randn((64, 128), device=DEVICE)
    rhs = torch.randn((256, 128), device=DEVICE)
    torch.testing.assert_close(matmul(lhs, rhs, transpose_rhs=True), matmul(lhs, rhs.T))


@pytest.mark.parametrize(
    ("autotune", "override", "expected"),
    [
        (True, None, "auto"),
        (True, "off", None),
        (False, None, None),
        (False, "auto", "auto"),
    ],
)
def test_matmul_prefetch_opt_in_honors_override(
    monkeypatch, autotune, override, expected
):
    from cuda.tile._backends._custom import current_options
    from cuda.tile._backends.xpu import normalize_options

    module = importlib.import_module("cutile_xpu_utils.matmul")
    if override is None:
        monkeypatch.delenv("CUTILE_XPU_PREFETCH", raising=False)
    else:
        monkeypatch.setenv("CUTILE_XPU_PREFETCH", override)
    lhs = torch.empty((256, 256), device=DEVICE, dtype=torch.bfloat16)
    rhs = torch.empty_like(lhs)

    def check_launch(*args):
        assert normalize_options(current_options()).prefetch == expected

    with patch.object(module.ct, "launch", side_effect=check_launch) as launch:
        module.matmul(lhs, rhs, autotune_prefetch=autotune)
    launch.assert_called_once()


@pytest.mark.parametrize(
    "transposed",
    [None, "lhs", "rhs"],
    ids=["row-major", "transposed-lhs", "transposed-rhs"],
)
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="streaming"),
        pytest.param({"shape": (1792, 2305, 2048)}, id="tail"),
        pytest.param({"shape": (1792, 1536, 2048)}, id="cached-rhs"),
        pytest.param({"shape": (1536, 8192, 512)}, id="short-k"),
        pytest.param({"shape": (512, 2304, 2048)}, id="underfilled"),
        pytest.param({"dtype": torch.float16}, id="fp16"),
        pytest.param({"strided": True, "preset": True}, id="packed-strided"),
        pytest.param({"chip": "pvc"}, id="other-chip"),
        pytest.param({"prefetch": "off"}, id="off"),
        pytest.param({"prefetch": None, "preset": True}, id="default"),
    ],
)
def test_streaming_matmul_preset(monkeypatch, overrides, transposed):
    from cuda.tile._backends._custom import current_options
    from cuda.tile._backends.xpu import normalize_options

    module = importlib.import_module("cutile_xpu_utils.matmul")
    monkeypatch.setenv("CUTILE_XPU_ARCH", overrides.get("chip", "bmg"))
    prefetch = overrides.get("prefetch", "auto")
    if prefetch is None:
        monkeypatch.delenv("CUTILE_XPU_PREFETCH", raising=False)
    else:
        monkeypatch.setenv("CUTILE_XPU_PREFETCH", prefetch)
    monkeypatch.setattr(module, "device_limits", lambda device: (16, 6 << 20))
    rows, cols, depth = overrides.get("shape", (1792, 2304, 2048))
    dtype = overrides.get("dtype", torch.bfloat16)
    physical_lhs = torch.empty(
        (depth, rows) if transposed == "lhs" else (rows, depth),
        device=DEVICE,
        dtype=dtype,
    )
    lhs = physical_lhs.T if transposed == "lhs" else physical_lhs
    transpose_rhs = transposed == "rhs"
    rhs = torch.empty(
        (cols, depth) if transpose_rhs else (depth, cols), device=DEVICE, dtype=dtype
    )
    strided = overrides.get("strided")
    if strided:
        lhs = lhs[:, :1].expand_as(lhs)

    def check_launch(stream, grid, kernel, args):
        options = normalize_options(current_options())
        if not overrides.get("preset", not overrides):
            assert options.xegpu_layout is None
        else:
            native = transposed == "rhs" or (transposed == "lhs" and not strided)
            assert options.xegpu_layout.subgroup_tile == (32, 64)
            assert options.xegpu_layout.load_tiles == ()
            assert options.xegpu_layout.prefetch_tiles == ()
            assert options.xegpu_layout.cached_loads == ()
            assert (
                options.prefetch
                == normalize_options(
                    {
                        "prefetch": {0: 1 if native else 2, 1: 1},
                    }
                ).prefetch
            )
            assert grid == (63, 1, 1)
            assert args[8] == 8
            if strided:
                assert args[0].is_contiguous()
            else:
                assert args[0].shape == physical_lhs.shape
                assert args[0].data_ptr() == physical_lhs.data_ptr()
            assert args[1].data_ptr() == rhs.data_ptr()

    with patch.object(module.ct, "launch", side_effect=check_launch) as launch:
        module.matmul(lhs, rhs, transpose_rhs=transpose_rhs)
    launch.assert_called_once()


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="cached-activation"),
        pytest.param({"preset": None}, id="no-opt-in"),
        pytest.param({"shape": (1792, 2048, 2048)}, id="cached-weight"),
        pytest.param({"shape": (1792, 2305, 2048)}, id="tail"),
        pytest.param({"shape": (512, 2304, 2048)}, id="underfilled"),
        pytest.param({"shape": (1792, 4608, 992)}, id="short-k"),
        pytest.param({"dtype": torch.float16}, id="fp16"),
        pytest.param({"dtype": torch.float32}, id="fp32"),
        pytest.param({"prefetch": "off"}, id="off"),
    ],
)
def test_fused_linear_prefetch_preset(monkeypatch, overrides):
    from cuda.tile._backends._custom import current_options
    from cuda.tile._backends.xpu import normalize_options

    module = importlib.import_module("cutile_xpu_utils.matmul")
    monkeypatch.setenv("CUTILE_XPU_ARCH", "bmg")
    monkeypatch.setenv("CUTILE_XPU_PREFETCH", overrides.get("prefetch", "auto"))
    monkeypatch.setattr(module, "device_limits", lambda device: (16, 8 << 20))
    rows, cols, depth = overrides.get("shape", (1792, 2304, 2048))
    dtype = overrides.get("dtype", torch.bfloat16)
    lhs = torch.empty((rows, depth), device=DEVICE, dtype=dtype)
    layer = torch.nn.Linear(depth, cols, device=DEVICE, dtype=dtype)

    def check_launch(stream, grid, kernel, args):
        options = normalize_options(current_options())
        if overrides:
            assert options.xegpu_layout is None
        else:
            assert options.xegpu_layout.subgroup_tile == (32, 64)
            assert options.xegpu_layout.load_tiles == ((0, 32, 32),)
            assert options.xegpu_layout.prefetch_tiles == ((0, 16, 16), (1, 16, 16))
            assert options.xegpu_layout.cached_loads == (1,)
            assert (
                options.prefetch
                == normalize_options({"prefetch": {0: 1, 1: 2}}).prefetch
            )
            assert grid == (63, 1, 1)
            assert args[8] == 8
            assert args[0].data_ptr() == lhs.data_ptr()
            assert args[1].data_ptr() == layer.weight.data_ptr()

    with patch.object(module.ct, "launch", side_effect=check_launch) as launch:
        module.linear(
            lhs,
            layer,
            post_op=_scale_tile,
            post_op_args=(2.0,),
            prefetch=overrides.get(
                "preset",
                module.Prefetch(
                    (1, 2), (32, 32), ((16, 16), (16, 16)), cached_loads=(1,)
                ),
            ),
        )
    launch.assert_called_once()


def test_fused_linear_tunes_prefetch_per_layout(monkeypatch):
    from cuda.tile._backends._custom import current_options
    from cuda.tile._backends.xpu import normalize_options

    module = importlib.import_module("cutile_xpu_utils.matmul")
    monkeypatch.setenv("CUTILE_XPU_ARCH", "bmg")
    monkeypatch.setenv("CUTILE_XPU_PREFETCH", "auto")
    monkeypatch.setattr(module, "device_limits", lambda device: (16, 8 << 20))
    control = module.Prefetch((1, 1), (32, 32))
    cached = control._replace(cached_loads=(1,))
    candidates = (control, cached)
    launch_options = []

    def check_launch(stream, grid, kernel, args):
        options = current_options()
        assert normalize_options(options).xegpu_layout.cached_loads == (1,)
        launch_options.append(options)

    result = SimpleNamespace(best=SimpleNamespace(config=cached))
    outputs = []
    with patch("cuda.tile.tune.exhaustive_search", return_value=result) as tune:
        with patch.object(module.ct, "launch", side_effect=check_launch) as launch:
            for depth in (2048, 2048, 2304):
                lhs = torch.empty((1792, depth), device=DEVICE, dtype=torch.bfloat16)
                layer = torch.nn.Linear(
                    depth, 2304, device=DEVICE, dtype=torch.bfloat16
                )
                outputs.append(
                    module.linear(
                        lhs,
                        layer,
                        post_op=_scale_tile,
                        post_op_args=(2.0,),
                        prefetch=candidates,
                    )
                )
    assert tune.call_count == 2
    assert all(call.args[0] == candidates for call in tune.call_args_list)
    assert launch.call_count == 3
    assert all(options is launch_options[0] for options in launch_options)
    assert len({output.data_ptr() for output in outputs}) == 3


def test_prefetch_preset_partial_m_group(monkeypatch):
    module = importlib.import_module("cutile_xpu_utils.matmul")
    if importlib.import_module("cuda.tile._backends.xpu")._detected_chip() != "bmg":
        pytest.skip("BF16 prefetch preset targets BMG")
    monkeypatch.delenv("CUTILE_XPU_PREFETCH", raising=False)
    monkeypatch.setattr(module, "device_limits", lambda device: (32, 24 << 20))
    set_all_seeds(123)
    lhs = torch.randint(-3, 4, (2560, 4096), device=DEVICE).to(torch.bfloat16)
    rhs = torch.randint(-3, 4, (4096, 4096), device=DEVICE).to(lhs.dtype)
    with patch.object(module.ct, "launch", wraps=module.ct.launch) as launch:
        actual = module.matmul(lhs, rhs)
    assert launch.call_args.args[3][8] == module.PREFETCHED.group_m
    expected = (lhs.float() @ rhs.float()).to(lhs.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_matmul_rejects_mismatched_reduction(transpose_rhs):
    from cutile_xpu_utils import linear
    from cutile_xpu_utils import matmul

    lhs = torch.empty((32, 64), device=DEVICE, dtype=torch.bfloat16)
    rhs = torch.empty((32, 32), device=DEVICE, dtype=lhs.dtype)
    with pytest.raises(ValueError):
        matmul(lhs, rhs, transpose_rhs=transpose_rhs)
    layer = torch.nn.Linear(32, 32, device=DEVICE, dtype=lhs.dtype)
    with pytest.raises(ValueError):
        linear(lhs, layer)


@pytest.mark.parametrize(
    ("rows", "reduction", "override", "short_k", "expected"),
    [
        (1024, 64, None, True, {0: 1, 1: 1}),
        (1024, 32, None, True, {}),
        (1000, 64, None, False, None),
        (1024, 64, "off", True, None),
    ],
)
def test_short_k_prefetch_default(
    monkeypatch, rows, reduction, override, short_k, expected
):
    from cuda.tile._backends._custom import current_options
    from cuda.tile._backends.xpu import normalize_options

    module = importlib.import_module("cutile_xpu_utils.matmul")
    monkeypatch.setenv("CUTILE_XPU_ARCH", "bmg")
    if override is None:
        monkeypatch.delenv("CUTILE_XPU_PREFETCH", raising=False)
    else:
        monkeypatch.setenv("CUTILE_XPU_PREFETCH", override)
    monkeypatch.setattr(module, "device_limits", lambda device: (32, 512 << 10))
    lhs = torch.empty((rows, reduction), device=DEVICE, dtype=torch.bfloat16)
    rhs = torch.empty((reduction, 1024), device=DEVICE, dtype=lhs.dtype)

    def check_launch(*args):
        options = normalize_options(current_options())
        assert options.assume_in_bounds is short_k
        assert options.prefetch == (
            None
            if expected is None
            else normalize_options({"prefetch": expected}).prefetch
        )

    with patch.object(module.ct, "launch", side_effect=check_launch) as launch:
        module.matmul(lhs, rhs)
    launch.assert_called_once()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_deep_narrow_mlp_reuses_hidden_buffers(dtype):
    from cutile_xpu_utils.matmul import linear
    from cutile_xpu_utils.mlp import _relu_post_op

    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model_type = runner.load_model(KERNELS / "level3/3_DeepNarrowMLP.py")
    set_all_seeds(123)
    model = model_type(2048, [512] * 4, 2048).to(device=DEVICE, dtype=dtype)
    module = importlib.import_module("cutile_xpu_utils.matmul")
    inputs = torch.randn((512, 2048), device=DEVICE, dtype=dtype)
    *hidden, last = list(model.network)[::2]
    expected = inputs
    for layer in hidden:
        expected = linear(expected, layer, post_op=_relu_post_op)
    expected = linear(expected, last).view(torch.int16)
    with patch.object(module.ct, "launch", wraps=module.ct.launch) as launch:
        actual = model(inputs)
        assert launch.call_count == 5
        hidden_outputs = [call.args[3][2] for call in launch.call_args_list[:-1]]
        assert hidden_outputs[0] is hidden_outputs[2]
        assert hidden_outputs[1] is hidden_outputs[3]
        assert hidden_outputs[0] is not hidden_outputs[1]
        assert actual is not hidden_outputs[0] and actual is not hidden_outputs[1]
    assert torch.equal(actual.view(torch.int16), expected)

    strided = inputs.T.contiguous().T
    assert torch.equal(model(strided).view(torch.int16), expected)


def test_matmul_transposed_both_no_copy():
    module = importlib.import_module("cutile_xpu_utils.matmul")
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/18_Matmul_with_transposed_both.py")()
    set_all_seeds(123)
    lhs = torch.randn((4096, 1024), device=DEVICE, dtype=torch.float16)
    rhs = torch.randn((2048, 4096), device=DEVICE, dtype=lhs.dtype)
    with patch.object(module.ct, "launch", wraps=module.ct.launch) as launch:
        actual = model(lhs, rhs)
    assert launch.call_count == 1
    operands = launch.call_args.args[3]
    assert operands[0] is rhs and operands[1] is lhs
    assert actual.stride() == (1, 1024)


@pytest.mark.parametrize(
    ("query_len", "key_len", "head_dim"),
    [(192, 320, 64), (192, 384, 64), (64, 256, 32)],
)
def test_sdpa_fp16(query_len, key_len, head_dim):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/97_ScaledDotProductAttention.py")
    set_all_seeds(123)
    shape = (1, 4, key_len, head_dim)
    query = torch.randn((1, 4, query_len, head_dim), device=DEVICE, dtype=torch.float16)
    key = torch.randn(shape, device=DEVICE, dtype=torch.float16)
    value = torch.randn_like(key)
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.double(), key.double(), value.double()
    )
    torch_error = torch.nn.functional.scaled_dot_product_attention(query, key, value)
    torch_error = (torch_error.double() - expected).abs().max()
    error = (model()(query, key, value).double() - expected).abs().max()
    assert error <= 2 * torch_error


@pytest.mark.parametrize("head_dim", [48, 80])
def test_sdpa_non_power_of_two_head_dim(head_dim):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/97_ScaledDotProductAttention.py")
    set_all_seeds(123)
    query = torch.randn((2, 2, 40, head_dim), device=DEVICE)
    key = torch.randn((2, 2, 70, head_dim), device=DEVICE)
    value = torch.randn_like(key)
    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value)
    torch.testing.assert_close(model()(query, key, value), expected)


@pytest.mark.parametrize("head_dim", [32, 64])
def test_sdpa_flat_bf16_matches_strided_fallback(head_dim):
    runner = KernelBenchRunner(device=DEVICE, backend=ai_hc.Backend.CUTILE)
    model = runner.load_model(KERNELS / "level1/97_ScaledDotProductAttention.py")()
    module = importlib.import_module(type(model).__module__)
    set_all_seeds(123)
    query = torch.randn((2, 4, 192, head_dim), device=DEVICE, dtype=torch.bfloat16)
    key = torch.randn((2, 4, 384, head_dim), device=DEVICE, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    strided_query = query.transpose(0, 1).contiguous().transpose(0, 1)

    with patch.object(module.ct, "launch", wraps=module.ct.launch) as launch:
        actual = model(query, key, value)
        assert launch.call_args.args[2] is module._attention_flat
        expected = model(strided_query, key, value)
        assert launch.call_args.args[2] is module._attention
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dim", [0, -1])
def test_log_softmax_axis(dim):
    from cutile_xpu_utils.reduction import softmax

    set_all_seeds(123)
    x = torch.randn((9, 513), device=DEVICE)
    torch.testing.assert_close(softmax(x, dim, log=True), torch.log_softmax(x, dim))


def _scale_tile(value, _dtype, args):
    (scale,) = args
    return value * scale


def test_linear_post_op_specializes_scalar_arguments():
    from cutile_xpu_utils import linear

    set_all_seeds(123)
    layer = torch.nn.Linear(32, 32, device=DEVICE, dtype=torch.bfloat16)
    x = torch.randn((8, 32), device=DEVICE, dtype=torch.bfloat16)
    with torch.no_grad():
        expected = layer(x)
        for scale in (0.5, -2.0, 0.5):
            actual = linear(x, layer, post_op=_scale_tile, post_op_args=(scale,))
            torch.testing.assert_close(actual, expected * scale)


def _original_sigmoid_scale_residual(value, dtype, args):
    (scale,) = args
    gate = round_to_dtype(sigmoid(value), dtype)
    return round_to_dtype(gate * scale, dtype) + value


@pytest.mark.parametrize("scale", (2.0, 3.0))
def test_bf16_sigmoid_scale_residual_domain(scale):
    epilogue = runpy.run_path(
        str(KERNELS / "level2/70_Gemm_Sigmoid_Scaling_ResidualAdd.py")
    )["_sigmoid_scale_residual"]
    values = torch.arange(1 << 16, dtype=torch.int32, device=DEVICE).to(torch.int16)
    values = values.view(torch.bfloat16)
    expected = unary(values, _original_sigmoid_scale_residual, (scale,))
    actual = unary(values, epilogue, (scale,))
    torch.testing.assert_close(actual.isnan(), expected.isnan())
    keep = ~expected.isnan()
    torch.testing.assert_close(
        actual.view(torch.int16)[keep], expected.view(torch.int16)[keep]
    )
