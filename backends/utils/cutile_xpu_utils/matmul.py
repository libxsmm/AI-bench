from functools import cache
from functools import lru_cache
from typing import Annotated

import cuda.tile as ct
import torch

from .elementwise import round_to_dtype

ConstInt = ct.Constant[int]
StaticArray = Annotated[ct.Array, ct.ArrayAnnotation(static_shape_dims=(0, 1))]

TILE_K = 32
GROUP_M = 4


def _mma_fp32(a, b, acc):
    """Use a three-part BF16 split and retain products through second order."""
    a_hi = a.astype(ct.bfloat16)
    b_hi = b.astype(ct.bfloat16)
    a_residual = a - a_hi.astype(ct.float32)
    b_residual = b - b_hi.astype(ct.float32)
    a_mid = a_residual.astype(ct.bfloat16)
    b_mid = b_residual.astype(ct.bfloat16)
    a_lo = (a_residual - a_mid.astype(ct.float32)).astype(ct.bfloat16)
    b_lo = (b_residual - b_mid.astype(ct.float32)).astype(ct.bfloat16)
    acc = ct.mma(a_lo, b_hi, acc)
    acc = ct.mma(a_hi, b_lo, acc)
    acc = ct.mma(a_mid, b_mid, acc)
    acc = ct.mma(a_mid, b_hi, acc)
    acc = ct.mma(a_hi, b_mid, acc)
    return ct.mma(a_hi, b_hi, acc)


@lru_cache()
def _make_matmul_kernel(post_op, post_op_args):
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
    ):
        M = A.shape[0]
        N = B.shape[1]
        bid = ct.bid(0)
        in_group = group_m * ct.cdiv(N, tn)
        first_m = (bid // in_group) * group_m
        size_m = min(ct.cdiv(M, tm) - first_m, group_m)
        bm = first_m + bid % size_m
        bn = (bid % in_group) // size_m

        acc = ct.full((tm, tn), 0, dtype=ct.float32)
        for k in range(ct.num_tiles(A, axis=1, shape=(tm, tk))):
            a = ct.load(
                A, index=(bm, k), shape=(tm, tk), padding_mode=ct.PaddingMode.ZERO
            )
            b = ct.load(
                B, index=(k, bn), shape=(tk, tn), padding_mode=ct.PaddingMode.ZERO
            )
            if A.dtype == ct.float32:
                acc = _mma_fp32(a, b, acc)
            else:
                acc = ct.mma(a, b, acc)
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
    num_k_tiles = ct.cdiv(A.shape[1], tk)
    part_tiles = ct.cdiv(num_k_tiles, splits)
    start = part * part_tiles
    end = start + part_tiles
    if num_k_tiles % splits:
        end = min(end, num_k_tiles)
    acc = ct.full((tm, tn), 0, dtype=ct.float32)
    for tile in range(start, end):
        left = ct.load(A, (row, tile), (tm, tk), padding_mode=ct.PaddingMode.ZERO)
        right = ct.load(B, (tile, col), (tk, tn), padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(left, right, acc)
    ct.store(partials, (part * ct.cdiv(A.shape[0], tm) + row, col), acc)


@ct.kernel
def _matmul_reduce_partials(
    partials: StaticArray, output: StaticArray, splits: ConstInt
):
    row, col = ct.bid(0), ct.bid(1)
    stride = partials.shape[0] // (splits * 16)
    acc = ct.full((16, 32), 0, dtype=ct.float32)
    for part in range(splits):
        acc += ct.load(partials, (part * stride + row, col), (16, 32))
    ct.store(output, (row, col), acc.astype(output.dtype))


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _block_io_cols(cols: int, elem_bytes: int) -> int:
    """Return a width of at least 32 bytes and a multiple of the 16-byte pitch alignment."""
    return max(_cdiv(cols * elem_bytes, 16) * 16, 32) // elem_bytes


def _block_io_operand(t: torch.Tensor, cols: int) -> torch.Tensor:
    """Returns t, or a zero-padded copy with `cols` columns if t is not 2D-block legal."""
    pitch = t.stride(0) * t.element_size()
    if (
        t.shape[1] == cols
        and t.stride(1) == 1
        and pitch % 16 == 0
        and t.data_ptr() % 64 == 0
    ):
        return t
    if t.shape[1] == cols:
        return t.clone(memory_format=torch.contiguous_format)
    padded = t.new_zeros((t.shape[0], cols))
    padded[:, : t.shape[1]] = t
    return padded


@cache
def _device_limits(index: int) -> tuple[int, int]:
    props = torch.xpu.get_device_properties(index)
    return props.gpu_subslice_count, props.last_level_cache_size


def _tile_config(M: int, N: int, K: int, A: torch.Tensor) -> tuple[int, int, int]:
    """Returns (tm, tn, block_threads); a tile is split over block_threads/16 subgroups."""
    xe_cores, l2_bytes = _device_limits(A.device.index or 0)
    if (M * K + K * N) * A.element_size() > l2_bytes:
        return 256, 256, 512
    if _cdiv(M, 128) * _cdiv(N, 512) >= xe_cores:
        return 128, 512, 512
    return 128, 256, 256


def _matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: torch.Tensor | None,
    post_op,
    post_op_args: tuple,
) -> torch.Tensor:
    M, K = A.shape
    _, N = B.shape
    elem = A.element_size()
    A = _block_io_operand(A, _block_io_cols(K, elem))
    B = _block_io_operand(B, _block_io_cols(N, elem))
    C = torch.empty((M, B.shape[1]), dtype=A.dtype, device=A.device)
    tm, tn, threads = _tile_config(M, N, K, A)
    grid = (_cdiv(M, tm) * _cdiv(C.shape[1], tn), 1, 1)
    with ct.backend_options({"block_threads": threads}):
        ct.launch(
            torch.xpu.current_stream(),
            grid,
            _make_matmul_kernel(post_op, post_op_args),
            (
                A,
                B,
                C,
                bias if bias is not None else C,
                bias is not None,
                tm,
                tn,
                TILE_K,
                GROUP_M,
            ),
        )
    return C if C.shape[1] == N else C[:, :N]


def matmul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Multiply rank-2 XPU tensors, using a BF16 split approximation for FP32."""
    return _matmul(A, B, None, None, ())


def matmul_split_k(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Use split-K for long, underfilled FP16/BF16 GEMMs with bounded scratch."""
    M, K = A.shape
    inner, N = B.shape
    if (
        A.dtype not in (torch.float16, torch.bfloat16)
        or A.dtype != B.dtype
        or K != inner
        or not M
        or not N
    ):
        return matmul(A, B)
    tm, tn, tk, threads = 64, 128, 128, 128
    splits = min(32, K // (16 * tk))
    if splits < 8:
        return matmul(A, B)

    default_tm, default_tn, _ = _tile_config(M, N, K, A)
    xe_cores, _ = _device_limits(A.device.index or 0)
    if _cdiv(M, default_tm) * _cdiv(N, default_tn) >= xe_cores:
        return matmul(A, B)

    elem = A.element_size()
    output_cols = _block_io_cols(N, elem)
    grid_m = _cdiv(M, tm)
    grid_n = _cdiv(output_cols, tn)
    partial_rows, partial_cols = splits * grid_m * tm, grid_n * tn
    if partial_rows * partial_cols * 4 > 8 * 1024**2:
        return matmul(A, B)

    A = _block_io_operand(A, _block_io_cols(K, elem))
    B = _block_io_operand(B, output_cols)
    partials = torch.empty(
        (partial_rows, partial_cols), dtype=torch.float32, device=A.device
    )
    output = torch.empty((M, output_cols), dtype=A.dtype, device=A.device)
    stream = torch.xpu.current_stream(A.device)
    with ct.backend_options({"block_threads": threads}):
        ct.launch(
            stream,
            (grid_m, grid_n, splits),
            _matmul_partials,
            (A, B, partials, tm, tn, tk, splits),
        )
    with ct.backend_options({"block_threads": 16}):
        ct.launch(
            stream,
            (_cdiv(M, 16), _cdiv(output_cols, 32), 1),
            _matmul_reduce_partials,
            (partials, output, splits),
        )
    return output if output_cols == N else output[:, :N]


def linear(
    x: torch.Tensor,
    layer: torch.nn.Linear,
    *,
    post_op=None,
    post_op_args: tuple = (),
) -> torch.Tensor:
    """Fuse post_op(rounded_fp32_tile, output_dtype, static_args) before storing."""
    rows = x.reshape(-1, x.shape[-1])
    result = _matmul(rows, layer.weight.T, layer.bias, post_op, post_op_args)
    return result.reshape(*x.shape[:-1], layer.out_features)
