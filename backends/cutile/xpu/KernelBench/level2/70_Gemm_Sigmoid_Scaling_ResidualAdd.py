from cutile_xpu_utils import linear
from cutile_xpu_utils.elementwise import round_to_dtype
from cutile_xpu_utils.elementwise import sigmoid
from torch import bfloat16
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
            autotune_prefetch=x.dtype == bfloat16,
            prefetch_lookahead=(1, 1),
            load_tile_a=(32, 16),
            prefetch_tiles=((16, 16), (16, 16)),
        )
