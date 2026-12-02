from backends.utils.cutile_xpu_utils import linear
from backends.utils.cutile_xpu_utils.elementwise import relu
from backends.utils.cutile_xpu_utils.elementwise import round_to_dtype
from torch import nn


def _subtract_multiply_relu(value, dtype, args):
    subtract_value, multiply_value = args
    value = round_to_dtype(value - subtract_value, dtype)
    value = round_to_dtype(value * multiply_value, dtype)
    return relu(value)


class Model(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return linear(
            x,
            self.linear,
            post_op=_subtract_multiply_relu,
            post_op_args=(self.subtract_value, self.multiply_value),
        )
