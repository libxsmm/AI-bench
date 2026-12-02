from backends.utils.cutile_xpu_utils.elementwise import softplus
from backends.utils.cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, softplus)
