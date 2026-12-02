from backends.utils.cutile_xpu_utils.reduction import softmax
import torch
from torch import nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax(x, dim=1)
