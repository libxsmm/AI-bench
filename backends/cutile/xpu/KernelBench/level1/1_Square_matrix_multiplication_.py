from backends.utils.cutile_xpu_utils import matmul
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul(A, B)
