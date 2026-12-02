from backends.utils.cutile_xpu_utils import linear
from backends.utils.cutile_xpu_utils.elementwise import round_to_dtype
from backends.utils.cutile_xpu_utils.elementwise import swish
import cuda.tile as ct
from torch import nn


def _swish_scale(value, dtype, args):
    (scale,) = args
    return round_to_dtype(swish(ct.astype(value, dtype)), dtype) * scale


class Model(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return linear(
            x, self.matmul, post_op=_swish_scale, post_op_args=(self.scaling_factor,)
        )
