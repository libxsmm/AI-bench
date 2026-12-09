from functools import cache
import os
from typing import Annotated

import cuda.tile as ct
import torch

ConstInt = ct.Constant[int]
StaticArray = Annotated[ct.Array, ct.ArrayAnnotation(static_shape_dims=(0, 1))]


@cache
def device_limits(device: torch.device) -> tuple[int, int]:
    """Returns the Xe-core count and last-level cache bytes."""
    props = torch.xpu.get_device_properties(device.index or 0)
    return props.gpu_subslice_count, props.last_level_cache_size


def enable_prefetch_autotuning(options) -> None:
    if not os.environ.get("CUTILE_XPU_PREFETCH"):
        options["prefetch"] = "auto"


def block_io_cols(cols: int, elem_bytes: int) -> int:
    """Return a width of at least 32 bytes and a multiple of the 16-byte pitch alignment."""
    return max(ct.cdiv(cols * elem_bytes, 16) * 16, 32) // elem_bytes


def block_io_operand(t: torch.Tensor, cols: int) -> torch.Tensor:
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


def mma_fp32(a, b, acc):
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
