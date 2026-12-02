from backends.utils.cutile_xpu_utils import linear
from backends.utils.cutile_xpu_utils.elementwise import leaky_relu
from backends.utils.cutile_xpu_utils.elementwise import round_to_dtype
from torch import nn


def _multiply_leaky_relu(value, dtype, args):
    multiplier, negative_slope = args
    value = round_to_dtype(value * multiplier, dtype)
    return leaky_relu(value, negative_slope)


class Model(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return linear(
            x,
            self.gemm,
            post_op=_multiply_leaky_relu,
            post_op_args=(self.multiplier, self.leaky_relu.negative_slope),
        )
