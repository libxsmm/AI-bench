from cutile_xpu_utils.elementwise import clamp_unit
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _hardtanh(value, _dtype, _args):
    return clamp_unit(value)


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _hardtanh)
