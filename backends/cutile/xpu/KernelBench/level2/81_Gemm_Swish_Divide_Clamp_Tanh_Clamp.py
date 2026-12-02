from backends.utils.cutile_xpu_utils import linear
from backends.utils.cutile_xpu_utils.elementwise import clamp_unit
from backends.utils.cutile_xpu_utils.elementwise import round_to_dtype
from backends.utils.cutile_xpu_utils.elementwise import swish
import cuda.tile as ct
from torch import nn


def _swish_tanh(value, dtype, _args):
    value = round_to_dtype(swish(ct.astype(value, dtype)), dtype)
    value = clamp_unit(round_to_dtype(value / 2.0, dtype))
    return clamp_unit(round_to_dtype(ct.tanh(value), dtype))


class Model(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return linear(x, self.gemm, post_op=_swish_tanh)
