import cuda.tile as ct
from cutile_xpu_utils.elementwise import expm1
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _elu(value, _dtype, args):
    (alpha,) = args
    return ct.where(value > 0.0, value, alpha * expm1(value))


class Model(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _elu, (self.alpha,))
