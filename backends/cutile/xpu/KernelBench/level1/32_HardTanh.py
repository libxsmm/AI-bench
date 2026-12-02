from backends.utils.cutile_xpu_utils.elementwise import clamp_unit
from backends.utils.cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, clamp_unit)
