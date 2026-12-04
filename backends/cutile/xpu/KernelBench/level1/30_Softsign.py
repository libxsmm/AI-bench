import cuda.tile as ct
from cutile_xpu_utils.elementwise import round_to_dtype
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _softsign(value, dtype, _args):
    return value / round_to_dtype(1.0 + ct.abs(value), dtype)


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _softsign)
