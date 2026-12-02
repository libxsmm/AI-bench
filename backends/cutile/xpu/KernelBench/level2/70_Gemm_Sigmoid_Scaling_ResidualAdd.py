from backends.utils.cutile_xpu_utils import linear
from backends.utils.cutile_xpu_utils.elementwise import round_to_dtype
from backends.utils.cutile_xpu_utils.elementwise import sigmoid
from torch import nn


def _sigmoid_scale_residual(value, dtype, args):
    (scale,) = args
    gate = round_to_dtype(sigmoid(value), dtype)
    return round_to_dtype(gate * scale, dtype) + value


class Model(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return linear(
            x,
            self.gemm,
            post_op=_sigmoid_scale_residual,
            post_op_args=(self.scaling_factor,),
        )
