from functools import lru_cache

import cuda.tile as ct
import torch

TILE_SIZE = 1024
PAIR_TILE_SIZE = TILE_SIZE // 2

# The tile helpers below take and return FP32 tiles.


def round_to_dtype(value, dtype):
    """Round to the tensor's storage dtype before continuing FP32 arithmetic."""
    return ct.astype(ct.astype(value, dtype), ct.float32)


def relu(value):
    return ct.where(value < 0.0, 0.0, value)


def leaky_relu(value, negative_slope):
    return ct.where(value > 0.0, value, value * negative_slope)


def expm1(x):
    """exp(x) - 1, with a degree-8 Taylor polynomial where the subtraction cancels."""
    series = 0.001388888888888889 + x * (
        0.0001984126984126984 + x * 2.48015873015873e-05
    )
    series = 0.041666666666666664 + x * (0.008333333333333333 + x * series)
    series = x * (1.0 + x * (0.5 + x * (0.16666666666666666 + x * series)))
    return ct.where(ct.abs(x) < 0.5, series, ct.exp(x) - 1.0)


def softplus(x):
    exp = ct.exp2(x * 1.4426950408889634)
    log1p = ct.where(
        exp < 0.0001, exp * (1.0 - 0.5 * exp), ct.log2(1.0 + exp) * 0.6931471805599453
    )
    return ct.where(x > 20.0, x, log1p)


def sigmoid(x):
    return 1.0 / (1.0 + ct.exp(-x))


def swish(x, dtype):
    return x * round_to_dtype(sigmoid(x), dtype)


def clamp_unit(x):
    return ct.where(x < -1.0, -1.0, ct.where(x > 1.0, 1.0, x))


@lru_cache
def _flat_kernel(fn, args):
    @ct.kernel
    def kernel(source: ct.IndexedWithInt64, output: ct.IndexedWithInt64):
        index = (ct.bid(0),)
        values = ct.load(source, index, (TILE_SIZE,), padding_mode=ct.PaddingMode.ZERO)
        values = fn(ct.astype(values, ct.float32), source.dtype, args)
        ct.store(output, index, ct.astype(values, output.dtype))

    return kernel


@lru_cache
def _packed_bf16_kernel(fn, args):
    @ct.kernel
    def kernel(source: ct.IndexedWithInt64, output: ct.IndexedWithInt64):
        index = (ct.bid(0),)
        words = ct.load(
            source, index, (PAIR_TILE_SIZE,), padding_mode=ct.PaddingMode.ZERO
        )
        low = fn(ct.bitcast(words << 16, ct.float32), ct.bfloat16, args)
        high = fn(ct.bitcast(words & -65536, ct.float32), ct.bfloat16, args)
        low_bits = ct.astype(
            ct.bitcast(ct.astype(low, ct.bfloat16), ct.uint16), ct.int32
        )
        high_bits = ct.astype(
            ct.bitcast(ct.astype(high, ct.bfloat16), ct.uint16), ct.int32
        )
        ct.store(output, index, low_bits | (high_bits << 16))

    return kernel


def pairs(x: torch.Tensor) -> torch.Tensor | None:
    """Returns non-empty contiguous 16-bit x as int32 pairs, or None."""
    if (
        x.element_size() != 2
        or not x.numel()
        or x.numel() % 2
        or not x.is_contiguous()
        or x.storage_offset() % 2
    ):
        return None
    return x.view(-1).view(torch.int32)


def launch_flat(kernel, source: torch.Tensor, output: torch.Tensor, tile: int, args=()):
    size = source.numel()
    with ct.backend_options(
        {"block_threads": 64, "assume_in_bounds": size % tile == 0}
    ):
        ct.launch(
            torch.xpu.current_stream(),
            (ct.cdiv(size, tile), 1, 1),
            kernel,
            (source, output, *args),
        )


def unary(x: torch.Tensor, fn, args: tuple = ()) -> torch.Tensor:
    """Apply fn(fp32_tile, storage_dtype, static_args) elementwise, keeping x's shape and dtype."""
    if not x.numel():
        return torch.empty_like(x)
    words = pairs(x) if x.dtype == torch.bfloat16 else None
    if words is not None:
        output = torch.empty_like(words)
        launch_flat(_packed_bf16_kernel(fn, args), words, output, PAIR_TILE_SIZE)
        return output.view(x.dtype).view_as(x)
    source = x.contiguous().view(-1)
    output = torch.empty_like(source)
    launch_flat(_flat_kernel(fn, args), source, output, TILE_SIZE)
    return output.view_as(x)
