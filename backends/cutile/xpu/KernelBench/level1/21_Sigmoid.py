from cutile_xpu_utils.elementwise import sigmoid
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _sigmoid(value, _dtype, _args):
    return sigmoid(value)


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _sigmoid)
