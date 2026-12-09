from functools import cache
from functools import lru_cache
from importlib import import_module
import os
from typing import NamedTuple

import cuda.tile as ct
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
UNROLL_K = 8
SPLIT_TK = 128
MIN_SPLITS = 8


class TileConfig(NamedTuple):
    """Output tile, K step, work-group size and traversal of a GEMM launch."""

    tm: int
    tn: int
    tk: int
    threads: int
    group_m: int = GROUP_M
    unroll_k: int = 1
    grid_2d: bool = False
    subgroup_tile: tuple[int, int] | None = None


STREAMING = TileConfig(256, 256, TILE_K, 512)
SHORT_K = TileConfig(32, 256, TILE_K, 64)
PREFETCHED = TileConfig(
    256, 256, TILE_K, 512, group_m=1, grid_2d=True, subgroup_tile=(32, 64)
)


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
def _make_matmul_kernel(
    post_op, post_op_args, unroll_k, grid_2d=False, transpose_lhs=False
):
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
        if grid_2d:
            bm, bn = ct.bid(0), ct.bid(1)
        else:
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
        if unroll_k > 1:
            for block in range(k_tiles // unroll_k):
                for step in ct.static_iter(range(unroll_k)):
                    k = block * unroll_k + step
                    acc = _mma_step(
                        A, B, acc, bm, bn, k, tm, tn, tk, transpose_rhs, transpose_lhs
                    )
        else:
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


def _transposed(t: torch.Tensor) -> bool:
    return t.stride(0) == 1 and t.stride(1) > 1


@cache
def _select_config(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    transpose_rhs: bool,
    transposed_lhs: bool,
    plain: bool,
) -> TileConfig:
    """Pick GEMM tiles; a tile is split over threads/16 subgroups. Tuned on B70."""
    xe_cores, l2_bytes = device_limits(device)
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
                # Lost 15-30% at K=8448 and K=16384 on B70.
                if (
                    dtype == torch.bfloat16
                    and not transposed_lhs
                    and K == 128 * wide_tk
                    and M % (128 * GROUP_M) == N % 512 == 0
                    and N >= 8 * 512
                    and 3 * xe_cores <= (M // 128) * (N // 512) <= 5 * xe_cores
                ):
                    return TileConfig(128, 512, 2 * wide_tk, 512, group_m=1)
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


def _launch(stream, kernel, A, B, C, bias, cfg: TileConfig, transpose_rhs: bool):
    tiles_m, tiles_n = ct.cdiv(C.shape[0], cfg.tm), ct.cdiv(C.shape[1], cfg.tn)
    grid = (tiles_m, tiles_n, 1) if cfg.grid_2d else (tiles_m * tiles_n, 1, 1)
    has_bias = bias is not None
    args = (A, B, C, bias if has_bias else C, has_bias, cfg.tm, cfg.tn, cfg.tk)
    ct.launch(stream, grid, kernel, (*args, cfg.group_m, transpose_rhs))


def _matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: torch.Tensor | None,
    post_op,
    post_op_args: tuple,
    *,
    transpose_rhs: bool,
    prefer_unrolled_k: bool = False,
    autotune_prefetch: bool = False,
    tile_config: TileConfig | None = None,
    prefetch_lookahead: tuple[int, int] | None = None,
    load_tile_a: tuple[int, int] | None = None,
    prefetch_tiles: tuple[tuple[int, int], tuple[int, int]] | None = None,
) -> torch.Tensor:
    M, K = A.shape
    N = B.shape[0 if transpose_rhs else 1]
    cfg = tile_config or _select_config(
        M,
        N,
        K,
        A.dtype,
        A.device,
        transpose_rhs=transpose_rhs,
        transposed_lhs=_transposed(A),
        plain=bias is None and post_op is None,
    )
    transpose_lhs = False
    if (
        tile_config is None
        and ((bias is None and post_op is None) or prefetch_lookahead is not None)
        and A.dtype == B.dtype == torch.bfloat16
        and os.getenv("CUTILE_XPU_PREFETCH") == "auto"
        and B.is_contiguous()
    ):
        tm, tn, tk = PREFETCHED[:3]
        xe_cores, l2_bytes = device_limits(A.device)
        streaming_rows = (
            min(M, N) if transpose_rhs and prefetch_lookahead is None else N
        )
        if (
            M % tm == N % tn == K % tk == 0
            and K >= 32 * tk
            and B.shape[1 if transpose_rhs else 0] == K
            and (M // tm) * (N // tn) >= 2 * xe_cores
            and streaming_rows * K * B.element_size() > l2_bytes
            and (A.is_contiguous() or (not transpose_rhs and A.T.is_contiguous()))
        ):
            chip = os.getenv("CUTILE_XPU_ARCH")
            if not chip:
                chip = import_module("cuda.tile._backends.xpu")._detected_chip()
            if chip == "bmg":
                cfg = PREFETCHED
                transpose_lhs = not A.is_contiguous()
    # Unrolling lost at 128 K tiles, beyond 256 and on heavier epilogues (B70).
    if (
        prefer_unrolled_k
        and A.element_size() == 2
        and cfg == STREAMING
        and K == 256 * TILE_K
        and M % cfg.tm == N % cfg.tn == 0
    ):
        cfg = cfg._replace(unroll_k=UNROLL_K)
    elem = A.element_size()
    k_cols = block_io_cols(K, elem)
    n_cols = block_io_cols(N, elem)
    A = block_io_operand(A.T, M) if transpose_lhs else block_io_operand(A, k_cols)
    B = block_io_operand(B, k_cols if transpose_rhs else n_cols)
    C = torch.empty((M, n_cols), dtype=A.dtype, device=A.device)
    kernel = _make_matmul_kernel(
        post_op, post_op_args, cfg.unroll_k, cfg.grid_2d, transpose_lhs
    )
    options = {"block_threads": cfg.threads}
    if cfg.subgroup_tile is not None:
        options["xegpu_layout"] = {
            "subgroup_tile": cfg.subgroup_tile,
            "load_tiles": {} if load_tile_a is None else {0: load_tile_a},
            "prefetch_tiles": {}
            if prefetch_tiles is None
            else dict(enumerate(prefetch_tiles)),
        }
    if cfg is PREFETCHED:
        ahead_a, ahead_b = prefetch_lookahead or (
            1 if transpose_lhs or transpose_rhs else 2,
            1,
        )
        options["prefetch"] = {0: ahead_a, 1: ahead_b}
    if cfg == SHORT_K or cfg.unroll_k > 1:
        # Both schedules are only selected for full tiles.
        options["assume_in_bounds"] = True
    if autotune_prefetch or (cfg == SHORT_K and K > cfg.tk):
        enable_prefetch_autotuning(options)
    with ct.backend_options(options):
        _launch(torch.xpu.current_stream(), kernel, A, B, C, bias, cfg, transpose_rhs)
    return C if n_cols == N else C[:, :N]


def _matmul_split_k(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor | None:
    """Split K over work-groups of a long GEMM that underfills the device."""
    M, K = A.shape
    N = B.shape[1]
    tm, tn, tk = 64, 128, SPLIT_TK
    splits = min(32, K // (16 * tk))
    if splits < MIN_SPLITS:
        return None
    xe_cores, l2_bytes = device_limits(A.device)
    cfg = _select_config(
        M,
        N,
        K,
        A.dtype,
        A.device,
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
    A = block_io_operand(A, block_io_cols(K, elem))
    B = block_io_operand(B, output_cols)
    partials = torch.empty(partials_shape, dtype=torch.float32, device=A.device)
    output = torch.empty((M, output_cols), dtype=A.dtype, device=A.device)
    stream = torch.xpu.current_stream()
    with ct.backend_options({"block_threads": 128}):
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
    tile_config: TileConfig | None = None,
) -> torch.Tensor:
    """Multiply rank-2 tensors; transpose_rhs interprets B as (N, K)."""
    if (
        tile_config is None
        and not transpose_rhs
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
        tile_config=tile_config,
    )


def linear(
    x: torch.Tensor,
    layer: torch.nn.Linear,
    *,
    post_op=None,
    post_op_args: tuple = (),
    prefer_unrolled_k: bool = False,
    autotune_prefetch: bool = False,
    prefetch_lookahead: tuple[int, int] | None = None,
    load_tile_a: tuple[int, int] | None = None,
    prefetch_tiles: tuple[tuple[int, int], tuple[int, int]] | None = None,
) -> torch.Tensor:
    """Fuse post_op(rounded_fp32_tile, output_dtype, static_args) before storing."""
    rows = x.reshape(-1, x.shape[-1])
    result = _matmul(
        rows,
        layer.weight,
        layer.bias,
        post_op,
        post_op_args,
        transpose_rhs=True,
        prefer_unrolled_k=prefer_unrolled_k,
        autotune_prefetch=autotune_prefetch,
        prefetch_lookahead=prefetch_lookahead,
        load_tile_a=load_tile_a,
        prefetch_tiles=prefetch_tiles,
    )
    return result.reshape(*x.shape[:-1], layer.out_features)


def launch_linears(
    stream, post_op, cfg: TileConfig, calls, *, autotune_prefetch: bool = False
) -> None:
    """Launch equally shaped (rows, layer, output) linears in one options scope."""
    kernel = _make_matmul_kernel(post_op, (), cfg.unroll_k)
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
