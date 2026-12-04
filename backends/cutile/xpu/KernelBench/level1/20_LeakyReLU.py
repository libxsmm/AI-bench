from cutile_xpu_utils.elementwise import leaky_relu
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _leaky_relu(value, _dtype, args):
    (negative_slope,) = args
    return leaky_relu(value, negative_slope)


class Model(nn.Module):
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _leaky_relu, (self.negative_slope,))
