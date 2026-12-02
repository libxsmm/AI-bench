from functools import lru_cache

from backends.utils.cutile_xpu_utils.elementwise import leaky_relu
from backends.utils.cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


@lru_cache()
def _make_transform(negative_slope):
    def transform(value):
        return leaky_relu(value, negative_slope)

    return transform


class Model(nn.Module):
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _make_transform(self.negative_slope))
