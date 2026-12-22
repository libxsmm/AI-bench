from functools import lru_cache
from importlib import import_module
import os
from typing import NamedTuple

import cuda.tile as ct
from cuda.tile._backends import _custom
import torch

from .common import ConstInt
from .common import StaticArray
from .common import block_io_cols
from .common import block_io_operand
from .common import device_limits
from .common import enable_prefetch_autotuning
from .common import mma_fp32
from .elementwise import round_to_dtype

TILE_K = 32
GROUP_M = 4
SPLIT_TK = 128
MIN_SPLITS = 8


class TileConfig(NamedTuple):
    """Output tile, K step, work-group size and traversal of a GEMM launch."""

    tm: int
    tn: int
    tk: int
    threads: int
    group_m: int = GROUP_M


class Prefetch(NamedTuple):
    """K lookahead and optional physical tiles and cache hints for GEMM loads."""

    ahead: tuple[int, int]
    load_tile_a: tuple[int, int] | None = None
    tiles: tuple[tuple[int, int], tuple[int, int]] | None = None
    cached_loads: tuple[int, ...] = ()


STREAMING = TileConfig(256, 256, TILE_K, 512)
SHORT_K = TileConfig(32, 256, TILE_K, 64)
SHORT_K_SINGLE = TileConfig(8, 256, TILE_K, 64, group_m=1)
SHORT_K_DOUBLE = TileConfig(16, 512, TILE_K, 64, group_m=1)
# Resident work-groups (two per Xe core on B70) sweep about 8x8 output tiles.
PREFETCHED = TileConfig(256, 256, TILE_K, 512, group_m=8)


def _mma_step(A, B, acc, bm, bn, k, tm, tn, tk, transpose_rhs, transpose_lhs=False):
    if not transpose_lhs:
        a = ct.load(A, (bm, k), (tm, tk), padding_mode=ct.PaddingMode.ZERO)
    if transpose_rhs:
        weight = ct.load(B, (bn, k), (tn, tk), padding_mode=ct.PaddingMode.ZERO)
        b = ct.transpose(weight, 0, 1)
    else:
        b = ct.load(B, (k, bn), (tk, tn), padding_mode=ct.PaddingMode.ZERO)
    if transpose_lhs:
        tile = ct.load(A, (k, bm), (tk, tm), padding_mode=ct.PaddingMode.ZERO)
        a = ct.transpose(tile, 0, 1)
    if A.dtype == ct.float32:
        acc = mma_fp32(a, b, acc)
    else:
        acc = ct.mma(a, b, acc)
    return acc


@lru_cache
def _make_matmul_kernel(post_op, post_op_args, transpose_lhs):
    @ct.kernel
    def kernel(
        A: StaticArray,
        B: StaticArray,
        C: StaticArray,
        bias,
        has_bias: ct.Constant[bool],
        tm: ConstInt,
        tn: ConstInt,
        tk: ConstInt,
        group_m: ConstInt,
        transpose_rhs: ct.Constant[bool],
    ):
        M = C.shape[0]
        N = C.shape[1]
        bid = ct.bid(0)
        in_group = group_m * ct.cdiv(N, tn)
        first_m = (bid // in_group) * group_m
        size_m = min(ct.cdiv(M, tm) - first_m, group_m)
        bm = first_m + bid % size_m
        bn = (bid % in_group) // size_m
        acc = ct.full((tm, tn), 0, dtype=ct.float32)
        if transpose_lhs:
            k_tiles = ct.num_tiles(A, axis=0, shape=(tk, tm))
        else:
            k_tiles = ct.num_tiles(A, axis=1, shape=(tm, tk))
        for k in range(k_tiles):
            acc = _mma_step(
                A, B, acc, bm, bn, k, tm, tn, tk, transpose_rhs, transpose_lhs
            )
        if has_bias:
            bias_tile = ct.load(bias, (bn,), (tn,), padding_mode=ct.PaddingMode.ZERO)
            acc = acc + ct.astype(bias_tile, ct.float32)
        if post_op is not None:
            acc = post_op(round_to_dtype(acc, C.dtype), C.dtype, post_op_args)
        ct.store(C, index=(bm, bn), tile=ct.astype(acc, C.dtype))

    return kernel


@ct.kernel
def _matmul_partials(
    A: StaticArray,
    B: StaticArray,
    partials: StaticArray,
    tm: ConstInt,
    tn: ConstInt,
    tk: ConstInt,
    splits: ConstInt,
):
    row, col, part = ct.bid(0), ct.bid(1), ct.bid(2)
    k_tiles = ct.cdiv(A.shape[1], tk)
    part_tiles = ct.cdiv(k_tiles, splits)
    acc = ct.full((tm, tn), 0, dtype=ct.float32)
    for k in range(part * part_tiles, min((part + 1) * part_tiles, k_tiles)):
        acc = _mma_step(A, B, acc, row, col, k, tm, tn, tk, False)
    ct.store(partials, (part * ct.cdiv(A.shape[0], tm) + row, col), acc)


@ct.kernel
def _matmul_reduce_partials(
    partials: StaticArray,
    output: StaticArray,
    tm: ConstInt,
    tn: ConstInt,
    splits: ConstInt,
):
    row, col = ct.bid(0), ct.bid(1)
    stride = partials.shape[0] // (splits * tm)
    acc = ct.full((tm, tn), 0, dtype=ct.float32)
    for part in range(splits):
        acc += ct.load(partials, (part * stride + row, col), (tm, tn))
    ct.store(output, (row, col), acc.astype(output.dtype))


class _SplitKPair:
    """Two compiled kernels specialized to one contiguous BF16 layout."""

    def __init__(self):
        self.kernels = None

    def launch(self, stream, grid, lhs, rhs, partials, output, tiles, options):
        if self.kernels is None:
            with ct.backend_options(options):
                main = _custom.compile_for_launch(
                    _matmul_partials, (lhs, rhs, partials, *tiles)
                ).loaded
            with ct.backend_options({"block_threads": 16, "prefetch": "off"}):
                reduce = _custom.compile_for_launch(
                    _matmul_reduce_partials, (partials, output, 16, 32, tiles[-1])
                ).loaded
            self.kernels = main, reduce
        main, reduce = self.kernels
        rows, cols = output.shape
        _custom.get_backend().launch_pair(
            stream,
            (main, grid, (lhs, rhs, partials)),
            (reduce, (rows // 16, cols // 32, 1), (partials, output)),
        )


@lru_cache(maxsize=32)
def _split_k_pair(backend, device, M, N, K, tiles):
    return _SplitKPair()


def _transposed(t: torch.Tensor) -> bool:
    return t.stride(0) == 1 and t.stride(1) > 1


def _contiguous(shape, strides) -> bool:
    """torch.Tensor.is_contiguous for a tensor with these sizes and strides."""
    if 0 in shape:
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size != 1:
            if stride != expected:
                return False
            expected *= size
    return True


def _on_bmg() -> bool:
    chip = os.getenv("CUTILE_XPU_ARCH")
    return (chip or import_module("cuda.tile._backends.xpu")._detected_chip()) == "bmg"


def _prefetch_off() -> bool:
    return os.getenv("CUTILE_XPU_PREFETCH") == "off"


def _prefetch_options(config, policy):
    layout = {"subgroup_tile": (32, 64)}
    if policy.load_tile_a is not None:
        layout["load_tiles"] = {0: policy.load_tile_a}
    if policy.tiles is not None:
        layout["prefetch_tiles"] = dict(enumerate(policy.tiles))
    if policy.cached_loads:
        layout["cached_loads"] = policy.cached_loads
    return {
        "block_threads": config.threads,
        "prefetch": dict(enumerate(policy.ahead)),
        "xegpu_layout": layout,
    }


@lru_cache(maxsize=32)
def _static_prefetch_options(config, policy):
    return ct.FrozenBackendOptions(_prefetch_options(config, policy))


class _PrefetchChoice:
    def __init__(self):
        self.policy = None

    def select(self, stream, grid, kernel, args, config, candidates):
        if self.policy is None:
            from cuda.tile.tune import exhaustive_search

            self.policy = exhaustive_search(
                candidates,
                stream,
                lambda _: grid,
                kernel,
                lambda _: args,
                quiet=True,
                context_fn=lambda policy: ct.backend_options(
                    _prefetch_options(config, policy)
                ),
            ).best.config
        return self.policy


@lru_cache(maxsize=128)
def _prefetch_choice(backend, kernel, device, layout, config, candidates):
    return _PrefetchChoice()


@lru_cache(maxsize=256)
def _select_config(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    xe_cores: int,
    l2_bytes: int,
    *,
    transpose_rhs: bool,
    transposed_lhs: bool,
    plain: bool,
) -> TileConfig:
    """Pick GEMM tiles; a tile is split over threads/16 subgroups. Tuned on B70."""
    elem = dtype.itemsize
    wide_tk = 128 // elem
    operand_bytes = (M * K + K * N) * elem
    narrow = plain and elem == 2
    if transpose_rhs and M <= 128 and min(K, N) >= 2048:
        if max(K, N) <= 4096:
            return TileConfig(32, 64, 128, 32)
        return TileConfig(128, 128, TILE_K, 128)
    if (
        narrow
        and not transpose_rhs
        and K <= 2 * TILE_K
        and M % 32 == N % 256 == K % TILE_K == 0
        and (M + N) * K * elem <= l2_bytes <= M * N * elem // 4
    ):
        return SHORT_K
    if (
        narrow
        and K >= 2048
        and transposed_lhs != transpose_rhs
        and 3 * xe_cores <= 2 * ct.cdiv(M, 128) * ct.cdiv(N, 256) <= 4 * xe_cores
    ):
        if (
            transposed_lhs
            and M % 128 == N % 256 == K % (2 * wide_tk) == 0
            and operand_bytes <= 5 * l2_bytes // 4
        ):
            return TileConfig(128, 256, 2 * wide_tk, 256, group_m=1)
        if (
            transpose_rhs
            and M % 256 == N % 128 == K % TILE_K == 0
            and operand_bytes <= l2_bytes
        ):
            return TileConfig(256, 128, TILE_K, 256)
    if narrow and not transpose_rhs and K >= wide_tk:
        if operand_bytes >= l2_bytes:
            if ct.cdiv(M, 128) * ct.cdiv(N, 512) >= xe_cores:
                return TileConfig(128, 512, wide_tk, 512)
        elif ct.cdiv(M, 128) * ct.cdiv(N, 256) >= 2 * xe_cores:
            if N % 256:
                return TileConfig(128, 128, wide_tk, 128)
            if K >= 2 * wide_tk:
                return TileConfig(128, 256, 2 * wide_tk, 256, group_m=1)
            return TileConfig(128, 256, wide_tk, 256)
        elif ct.cdiv(M, 64) * ct.cdiv(N, 128) >= xe_cores:
            return TileConfig(64, 128, TILE_K, 128)
    if operand_bytes > l2_bytes:
        return STREAMING
    if ct.cdiv(M, 128) * ct.cdiv(N, 512) >= xe_cores:
        return TileConfig(128, 512, TILE_K, 512)
    return TileConfig(128, 256, TILE_K, 256)


class _Plan(NamedTuple):
    config: TileConfig
    transpose_lhs: bool
    k_cols: int
    n_cols: int
    kernel: object
    grid: tuple[int, int, int]
    # None when the prefetch policy is tuned among candidates at launch.
    options: ct.FrozenBackendOptions | None


@lru_cache(maxsize=256)
def _plan(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    rhs_dtype: torch.dtype,
    xe_cores: int,
    l2_bytes: int,
    lhs_strides: tuple[int, int],
    post_op,
    post_op_args: tuple,
    has_bias: bool,
    transpose_rhs: bool,
    autotune_prefetch: bool,
    prefetch: Prefetch | tuple[Prefetch, ...] | None,
    prefetch_env: str | None,
    chip_env: str | None,
) -> _Plan:
    """Launch decisions that depend only on shapes, layouts and settings."""
    plain = not has_bias and post_op is None
    elem = dtype.itemsize
    prefetch_off = prefetch_env == "off"
    on_bmg = (
        chip_env or import_module("cuda.tile._backends.xpu")._detected_chip()
    ) == "bmg"
    cfg = None
    # Fused epilogues opt in with a validated prefetch policy.
    if (plain or prefetch) and dtype == rhs_dtype == torch.bfloat16:
        tm, tn, tk = PREFETCHED[:3]
        # Plain native-RHS GEMMs also need a streaming LHS.
        streaming_rows = min(M, N) if transpose_rhs and plain else N
        if (
            M % tm == N % tn == K % tk == 0
            and K >= 32 * tk
            and (M // tm) * (N // tn) >= 2 * xe_cores
            and streaming_rows * K * rhs_dtype.itemsize > l2_bytes
            and not prefetch_off
            and on_bmg
        ):
            cfg = PREFETCHED
    # The layout supports one physical transpose; other layouts are packed at launch.
    transpose_lhs = (
        cfg is PREFETCHED
        and not transpose_rhs
        and not _contiguous((M, K), lhs_strides)
        and _contiguous((K, M), lhs_strides[::-1])
    )
    if cfg is None:
        cfg = _select_config(
            M,
            N,
            K,
            dtype,
            xe_cores,
            l2_bytes,
            transpose_rhs=transpose_rhs,
            transposed_lhs=lhs_strides[0] == 1 and lhs_strides[1] > 1,
            plain=plain,
        )
    short_k = cfg is SHORT_K
    if short_k and dtype == rhs_dtype == torch.bfloat16 and on_bmg:
        if K == TILE_K:
            cfg = SHORT_K_SINGLE
        elif N % SHORT_K_DOUBLE.tn == 0:
            cfg = SHORT_K_DOUBLE
    k_cols = block_io_cols(K, elem)
    n_cols = block_io_cols(N, elem)
    kernel = _make_matmul_kernel(post_op, post_op_args, transpose_lhs)
    grid = (ct.cdiv(M, cfg.tm) * ct.cdiv(n_cols, cfg.tn), 1, 1)
    options = {"block_threads": cfg.threads}
    if cfg is PREFETCHED:
        default_a = 1 if transpose_lhs or transpose_rhs else 2
        prefetch = prefetch or Prefetch((default_a, 1))
        if not isinstance(prefetch, Prefetch):
            return _Plan(cfg, transpose_lhs, k_cols, n_cols, kernel, grid, None)
        return _Plan(
            cfg,
            transpose_lhs,
            k_cols,
            n_cols,
            kernel,
            grid,
            _static_prefetch_options(cfg, prefetch),
        )
    if cfg is SHORT_K_DOUBLE and not prefetch_off:
        options["prefetch"] = {0: 1, 1: 1}
    elif cfg is SHORT_K_SINGLE and not prefetch_off:
        options["prefetch"] = {}
    elif autotune_prefetch or (cfg is SHORT_K and K > cfg.tk):
        enable_prefetch_autotuning(options)
    if short_k:
        # Only selected for full tiles.
        options["assume_in_bounds"] = True
    return _Plan(
        cfg,
        transpose_lhs,
        k_cols,
        n_cols,
        kernel,
        grid,
        ct.FrozenBackendOptions(options),
    )


def _matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: torch.Tensor | None,
    post_op,
    post_op_args: tuple,
    *,
    transpose_rhs: bool,
    autotune_prefetch: bool = False,
    prefetch: Prefetch | tuple[Prefetch, ...] | None = None,
) -> torch.Tensor:
    M, K = A.shape
    N = B.shape[0 if transpose_rhs else 1]
    device = A.device
    has_bias = bias is not None
    environ = os.environ
    plan = _plan(
        M,
        N,
        K,
        A.dtype,
        B.dtype,
        *device_limits(device),
        A.stride(),
        post_op,
        post_op_args,
        has_bias,
        transpose_rhs,
        autotune_prefetch,
        prefetch,
        environ.get("CUTILE_XPU_PREFETCH"),
        environ.get("CUTILE_XPU_ARCH"),
    )
    cfg, transpose_lhs, k_cols, n_cols, kernel, grid, options = plan
    A = block_io_operand(A.T, M) if transpose_lhs else block_io_operand(A, k_cols)
    B = block_io_operand(B, k_cols if transpose_rhs else n_cols)
    C = torch.empty((M, n_cols), dtype=A.dtype, device=device)
    args = (
        A,
        B,
        C,
        bias if has_bias else C,
        has_bias,
        *cfg[:3],
        cfg.group_m,
        transpose_rhs,
    )
    stream = torch.xpu.current_stream(device.index)
    if options is None:
        layout = (M, N, K, bias.dtype if has_bias else None, transpose_rhs)
        choice = _prefetch_choice(
            _custom._active_backend(), kernel, device, layout, cfg, prefetch
        )
        options = _static_prefetch_options(
            cfg, choice.select(stream, grid, kernel, args, cfg, prefetch)
        )
    with ct.backend_options(options):
        ct.launch(stream, grid, kernel, args)
    return C if n_cols == N else C[:, :N]


def _matmul_split_k(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor | None:
    """Split K over work-groups of a long GEMM that underfills the device."""
    M, K = A.shape
    N = B.shape[1]
    device = A.device
    tm, tn, tk = 64, 128, SPLIT_TK
    splits = min(32, K // (16 * tk))
    xe_cores, l2_bytes = device_limits(device)
    cfg = _select_config(
        M,
        N,
        K,
        A.dtype,
        xe_cores,
        l2_bytes,
        transpose_rhs=False,
        transposed_lhs=_transposed(A),
        plain=True,
    )
    if ct.cdiv(M, cfg.tm) * ct.cdiv(N, cfg.tn) >= xe_cores:
        return None
    elem = A.element_size()
    output_cols = block_io_cols(N, elem)
    grid_m, grid_n = ct.cdiv(M, tm), ct.cdiv(output_cols, tn)
    partials_shape = (splits * grid_m * tm, grid_n * tn)
    if partials_shape[0] * partials_shape[1] * 4 > l2_bytes:
        return None
    options: dict = {"block_threads": 128}
    tuned = (
        A.dtype == B.dtype == torch.bfloat16
        and M % tm == N % tn == K % (splits * tk) == 0
        and grid_m * grid_n * splits >= 2 * xe_cores
        and min(M, N) * K * elem > l2_bytes
        and not _prefetch_off()
        and _on_bmg()
    )
    if tuned:
        tk = TILE_K
        if grid_m % 2 == 0 and grid_m * grid_n * splits >= 8 * xe_cores:
            tm *= 2
            grid_m //= 2
        options = {
            "block_threads": 4 * tm,
            "prefetch": {0: 1, 1: 1},
            "xegpu_layout": {
                "subgroup_tile": (16, 32),
                "load_tiles": {0: (16, 32), 1: (32, 32)},
            },
        }
    A = block_io_operand(A, block_io_cols(K, elem))
    B = block_io_operand(B, output_cols)
    partials = torch.empty(partials_shape, dtype=torch.float32, device=device)
    output = torch.empty((M, output_cols), dtype=A.dtype, device=device)
    stream = torch.xpu.current_stream(device.index)
    if tuned:
        tiles = (tm, tn, tk, splits)
        _split_k_pair(_custom.get_backend(), device, M, N, K, tiles).launch(
            stream, (grid_m, grid_n, splits), A, B, partials, output, tiles, options
        )
        return output
    with ct.backend_options(options):
        ct.launch(
            stream,
            (grid_m, grid_n, splits),
            _matmul_partials,
            (A, B, partials, tm, tn, tk, splits),
        )
    with ct.backend_options({"block_threads": 16}):
        ct.launch(
            stream,
            (ct.cdiv(M, 16), ct.cdiv(output_cols, 32), 1),
            _matmul_reduce_partials,
            (partials, output, 16, 32, splits),
        )
    return output if output_cols == N else output[:, :N]


def matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    transpose_rhs: bool = False,
    autotune_prefetch: bool = False,
) -> torch.Tensor:
    """Multiply rank-2 tensors; transpose_rhs interprets B as (N, K)."""
    if A.shape[1] != B.shape[1 if transpose_rhs else 0]:
        raise ValueError(f"matmul: incompatible shapes {A.shape} and {B.shape}")
    if (
        not transpose_rhs
        and A.shape[1] >= MIN_SPLITS * 16 * SPLIT_TK
        and (C := _matmul_split_k(A, B)) is not None
    ):
        return C
    return _matmul(
        A,
        B,
        None,
        None,
        (),
        transpose_rhs=transpose_rhs,
        autotune_prefetch=autotune_prefetch,
    )


def linear(
    x: torch.Tensor,
    layer: torch.nn.Linear,
    *,
    post_op=None,
    post_op_args: tuple = (),
    autotune_prefetch: bool = False,
    prefetch: Prefetch | tuple[Prefetch, ...] | None = None,
) -> torch.Tensor:
    """Fuse post_op(rounded_fp32_tile, output_dtype, static_args) before storing.

    `prefetch` opts an epilogue into the BF16 streaming preset. A tuple of
    candidates selects a policy once per operand layout by timing the kernel.
    """
    if x.shape[-1] != layer.in_features:
        raise ValueError(f"linear: expected {layer.in_features} input features")
    rows = x.reshape(-1, x.shape[-1])
    result = _matmul(
        rows,
        layer.weight,
        layer.bias,
        post_op,
        post_op_args,
        transpose_rhs=True,
        autotune_prefetch=autotune_prefetch,
        prefetch=prefetch,
    )
    return result.reshape(*x.shape[:-1], layer.out_features)


def launch_linears(
    stream, post_op, cfg: TileConfig, calls, *, autotune_prefetch: bool = False
) -> None:
    """Launch equally shaped (rows, layer, output) linears in one options scope."""
    kernel = _make_matmul_kernel(post_op, (), False)
    rows, _, output = calls[0]
    grid = (ct.cdiv(rows.shape[0], cfg.tm) * ct.cdiv(output.shape[1], cfg.tn), 1, 1)
    tiles = (cfg.tm, cfg.tn, cfg.tk, cfg.group_m, True)
    options = {"block_threads": cfg.threads}
    if autotune_prefetch:
        enable_prefetch_autotuning(options)
    with ct.backend_options(options):
        for rows, layer, output in calls:
            bias = layer.bias
            has_bias = bias is not None
            args = (rows, layer.weight, output, bias if has_bias else output, has_bias)
            ct.launch(stream, grid, kernel, (*args, *tiles))
