from backends.utils.cutile_xpu_utils import linear
from backends.utils.cutile_xpu_utils.elementwise import round_to_dtype
from backends.utils.cutile_xpu_utils.elementwise import softplus
import cuda.tile as ct
from torch import nn


def _mish(value):
    return value * ct.tanh(softplus(value))


def _mish_twice(value, dtype, _args):
    return _mish(round_to_dtype(_mish(value), dtype))


class Model(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return linear(x, self.linear, post_op=_mish_twice)
