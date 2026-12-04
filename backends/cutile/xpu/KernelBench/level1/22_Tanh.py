import cuda.tile as ct
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _tanh(value, _dtype, _args):
    magnitude = ct.abs(value)
    exponential = ct.exp2(-2.8853900817779268 * magnitude)
    positive = (1.0 - exponential) / (1.0 + exponential)
    square = value * value
    small = value * (
        1.0 + square * (-0.3333333333333333 + 0.13333333333333333 * square)
    )
    return ct.where(
        magnitude <= 0.125, small, ct.where(value < 0.0, -positive, positive)
    )


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _tanh)
