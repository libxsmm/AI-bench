from backends.utils.cutile_xpu_utils import matmul_split_k
import torch
from torch import nn


class Model(nn.Module):
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_split_k(A, B)
