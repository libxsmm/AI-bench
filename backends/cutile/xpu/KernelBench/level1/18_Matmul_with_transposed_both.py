from cutile_xpu_utils import matmul
import torch
from torch import nn


class Model(nn.Module):
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul(B, A, autotune_prefetch=A.dtype == torch.bfloat16).T
