from backends.utils.cutile_xpu_utils.elementwise import unary
import cuda.tile as ct
import torch
from torch import nn


def _tanh(value):
    return ct.tanh(ct.astype(value, ct.float32))


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _tanh)
