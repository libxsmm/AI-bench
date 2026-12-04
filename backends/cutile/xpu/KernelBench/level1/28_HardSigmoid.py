import cuda.tile as ct
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _hard_sigmoid(value, _dtype, _args):
    return ct.where(
        value <= -3.0, 0.0, ct.where(value >= 3.0, 1.0, (value + 3.0) / 6.0)
    )


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _hard_sigmoid)
