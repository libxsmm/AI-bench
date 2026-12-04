from cutile_xpu_utils.elementwise import swish
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _swish(value, dtype, _args):
    return swish(value, dtype)


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _swish)
