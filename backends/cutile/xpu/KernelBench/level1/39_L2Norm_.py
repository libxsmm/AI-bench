from cutile_xpu_utils.reduction import norm
import torch
from torch import nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return norm(x, dim=1, l2=True, autotune_prefetch=x.dtype == torch.float32)
