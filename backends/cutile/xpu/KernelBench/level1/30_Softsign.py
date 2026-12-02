from backends.utils.cutile_xpu_utils.elementwise import round_to_dtype
from backends.utils.cutile_xpu_utils.elementwise import unary
import cuda.tile as ct
import torch
from torch import nn


def _softsign(value):
    x = ct.astype(value, ct.float32)
    return x / round_to_dtype(1.0 + ct.abs(x), value.dtype)


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unary(x, _softsign)
