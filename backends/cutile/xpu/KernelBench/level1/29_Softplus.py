from cutile_xpu_utils.elementwise import softplus
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _softplus(value, _dtype, _args):
    return softplus(value)


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _softplus)
