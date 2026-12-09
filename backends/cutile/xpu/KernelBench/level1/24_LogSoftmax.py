from cutile_xpu_utils.reduction import softmax
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax(
            x, dim=self.dim, log=True, autotune_prefetch=x.dtype == torch.float32
        )
