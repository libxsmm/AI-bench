from functools import lru_cache

from backends.utils.cutile_xpu_utils.elementwise import expm1
from backends.utils.cutile_xpu_utils.elementwise import unary
import cuda.tile as ct
import torch
from torch import nn


@lru_cache()
def _make_transform(alpha):
    def transform(value):
        value = ct.astype(value, ct.float32)
        return ct.where(value > 0.0, value, alpha * expm1(value))

    return transform


class Model(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _make_transform(self.alpha))
