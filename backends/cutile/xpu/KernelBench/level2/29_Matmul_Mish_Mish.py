import cuda.tile as ct
from cutile_xpu_utils import Prefetch
from cutile_xpu_utils import linear
from cutile_xpu_utils.elementwise import round_to_dtype
from torch import nn


def _mish(value):
    """Evaluate tanh(softplus(value)) with exp(-abs(value)) to avoid overflow."""
    exp_abs = ct.exp2(-ct.abs(value) * 1.4426950408889634)
    exp_sq = exp_abs * exp_abs
    exp_twice = 2.0 * exp_abs
    negative = value < 0.0
    numerator = ct.where(negative, exp_sq + exp_twice, 1.0 + exp_twice)
    denominator = numerator + ct.where(negative, 2.0, 2.0 * exp_sq)
    return value * (numerator / denominator)


def _mish_twice(value, dtype, _args):
    return _mish(round_to_dtype(_mish(value), dtype))


class Model(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return linear(
            x,
            self.linear,
            post_op=_mish_twice,
            prefetch=Prefetch((1, 2), (32, 32), ((16, 16), (8, 32))),
        )
