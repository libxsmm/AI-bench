from backends.utils.cutile_xpu_utils.elementwise import unary
import cuda.tile as ct
import torch
from torch import nn


def _hard_sigmoid(value):
    value = ct.astype(value, ct.float32)
    return ct.where(
        value <= -3.0, 0.0, ct.where(value >= 3.0, 1.0, (value + 3.0) / 6.0)
    )


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _hard_sigmoid)
