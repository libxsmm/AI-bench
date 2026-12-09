import cuda.tile as ct
from cutile_xpu_utils import linear
from cutile_xpu_utils.elementwise import clamp_unit
from cutile_xpu_utils.elementwise import round_to_dtype
from cutile_xpu_utils.elementwise import swish
import torch
from torch import nn


def _swish_half_clamp(value, dtype):
    value = round_to_dtype(swish(value, dtype), dtype)
    return clamp_unit(round_to_dtype(value / 2.0, dtype))


def _swish_tanh(value, dtype, _args):
    return ct.tanh(_swish_half_clamp(value, dtype))


def _tanh_bf16(value):
    """Approximate tanh on [-1, 1] with the same rounded BF16 result."""
    square = value * value
    fourth = square * square
    low = 0.9999993948 - 0.3332895137 * square
    middle = 0.1328072065 - 0.0515859884 * square
    high = 0.01672085518 - 0.003058229038 * square
    return value * (low + fourth * (middle + fourth * high))


def _tanh_fp16(value):
    """Preserve the rounded FP16 result, including the small-input boundary."""
    square = value * value
    fourth = square * square
    low = 0.9999993948 - 0.3332895137 * square
    middle = 0.1328072065 - 0.0515859884 * square
    high = 0.01672085518 - 0.003058229038 * square
    return value * (low + fourth * (middle + fourth * high))


def _tanh_fp16(value):
    """Preserve the rounded FP16 result, including the small-input boundary."""
    square = value * value
    poly = -0.006194324835 + square * 0.001038025097
    poly = 0.02027970829 + square * poly
    poly = -0.05345164637 + square * poly
    poly = 0.1332507615 + square * poly
    poly = -0.3333282798 + square * poly
    result = value * (0.9999999486 + square * poly)
    return ct.where(ct.abs(value) <= 0.0283966064453125, value, result)


def _swish_tanh_bf16(value, dtype, _args):
    return _tanh_bf16(_swish_half_clamp(value, dtype))


def _swish_tanh_fp16(value, dtype, _args):
    return _tanh_fp16(_swish_half_clamp(value, dtype))


POST_OPS = {torch.bfloat16: _swish_tanh_bf16, torch.float16: _swish_tanh_fp16}


class Model(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        post_op = POST_OPS.get(x.dtype, _swish_tanh)
        return linear(
            x, self.gemm, post_op=post_op, autotune_prefetch=x.dtype == torch.bfloat16
        )
