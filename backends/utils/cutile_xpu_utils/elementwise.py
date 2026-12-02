from functools import lru_cache

import cuda.tile as ct
import torch

TILE_SIZE = 2048


def round_to_dtype(value, dtype):
    """Round to the tensor's storage dtype before continuing FP32 arithmetic."""
    return ct.astype(ct.astype(value, dtype), ct.float32)


def relu(value):
    value = ct.astype(value, ct.float32)
    return ct.where(value < 0.0, 0.0, value)


def leaky_relu(value, negative_slope):
    value = ct.astype(value, ct.float32)
    return ct.where(value > 0.0, value, value * negative_slope)


def expm1(x):
    return ct.where(ct.abs(x) < 0.0001, x * (1.0 + 0.5 * x), ct.exp(x) - 1.0)


def softplus(x):
    x = ct.astype(x, ct.float32)
    exp = ct.exp(x)
    log1p = ct.where(exp < 0.0001, exp * (1.0 - 0.5 * exp), ct.log(1.0 + exp))
    return ct.where(x > 20.0, x, log1p)


def sigmoid(x):
    x = ct.astype(x, ct.float32)
    return 1.0 / (1.0 + ct.exp(-x))


def swish(x):
    return ct.astype(x, ct.float32) * round_to_dtype(sigmoid(x), x.dtype)


def clamp_unit(x):
    x = ct.astype(x, ct.float32)
    return ct.where(x < -1.0, -1.0, ct.where(x > 1.0, 1.0, x))


@lru_cache()
def _make_unary_kernel(transform):
    @ct.kernel
    def kernel(source, output):
        index = (ct.bid(0),)
        values = ct.load(source, index, (TILE_SIZE,), padding_mode=ct.PaddingMode.ZERO)
        ct.store(output, index, ct.astype(transform(values), output.dtype))

    return kernel


def unary(x: torch.Tensor, transform) -> torch.Tensor:
    """Apply a tile transform to a tensor, preserving its shape and storage dtype."""
    flat = x.reshape(-1)
    y = torch.empty_like(flat, memory_format=torch.contiguous_format)
    if flat.numel():
        with ct.backend_options({"block_threads": 128}):
            ct.launch(
                torch.xpu.current_stream(),
                (ct.cdiv(flat.numel(), TILE_SIZE), 1, 1),
                _make_unary_kernel(transform),
                (flat, y),
            )
    return y.view(x.shape)
