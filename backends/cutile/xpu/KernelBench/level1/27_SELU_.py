from backends.utils.cutile_xpu_utils.elementwise import expm1
from backends.utils.cutile_xpu_utils.elementwise import unary
import cuda.tile as ct
import torch
from torch import nn


def _selu(value):
    value = ct.astype(value, ct.float32)
    activated = ct.where(value > 0.0, value, 1.6732632423543772 * expm1(value))
    return 1.0507009873554805 * activated


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _selu)
