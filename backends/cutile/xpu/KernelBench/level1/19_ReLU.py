import cuda.tile as ct
from cutile_xpu_utils.elementwise import PAIR_TILE_SIZE
from cutile_xpu_utils.elementwise import launch_flat
from cutile_xpu_utils.elementwise import pairs
from cutile_xpu_utils.elementwise import relu
from cutile_xpu_utils.elementwise import unary
import torch
from torch import nn


def _relu_bits(bits, negative_infinity):
    """Clear negative nonzero values while preserving signed zero and NaNs."""
    return ct.where((bits > 0x8000) & (bits <= negative_infinity), 0, bits)


@ct.kernel
def _relu_pairs(
    source: ct.IndexedWithInt64,
    output: ct.IndexedWithInt64,
    negative_infinity: ct.Constant[int],
):
    index = (ct.bid(0),)
    words = ct.load(source, index, (PAIR_TILE_SIZE,), padding_mode=ct.PaddingMode.ZERO)
    low = _relu_bits(words & 0xFFFF, negative_infinity)
    high = _relu_bits((words >> 16) & 0xFFFF, negative_infinity)
    ct.store(output, index, (high << 16) | low)


def _relu(value, _dtype, _args):
    return relu(value)


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        words = pairs(x)
        if words is None:
            return unary(x, _relu)
        output = torch.empty_like(words)
        negative_infinity = 0xFF80 if x.dtype == torch.bfloat16 else 0xFC00
        launch_flat(_relu_pairs, words, output, PAIR_TILE_SIZE, (negative_infinity,))
        return output.view(x.dtype).view_as(x)
