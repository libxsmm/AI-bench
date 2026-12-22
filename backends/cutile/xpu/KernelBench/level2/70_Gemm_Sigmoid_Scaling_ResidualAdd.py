import cuda.tile as ct
from cutile_xpu_utils import Prefetch
from cutile_xpu_utils import linear
from cutile_xpu_utils.elementwise import round_to_dtype
from cutile_xpu_utils.elementwise import sigmoid
from torch import nn

_PREFETCH_TILES = ((16, 16), (16, 16))
_PREFETCH_POLICIES = (
    Prefetch((1, 1), (32, 32), _PREFETCH_TILES),
    Prefetch((1, 1), (32, 32), _PREFETCH_TILES, cached_loads=(1,)),
    Prefetch((1, 2), (32, 32), _PREFETCH_TILES, cached_loads=(1,)),
)


def _sigmoid_scale_residual(value, dtype, args):
    (scale,) = args
    if dtype == ct.bfloat16:
        gate = ct.truediv(
            1.0,
            1.0 + ct.exp2(value * -1.4426950408889634),
            rounding_mode=ct.RoundingMode.APPROX,
        )
    else:
        gate = sigmoid(value)
    gate = round_to_dtype(gate, dtype)
    scaled = gate * scale
    if dtype != ct.bfloat16 or scale != 2.0:
        scaled = round_to_dtype(scaled, dtype)
    return scaled + value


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
            prefetch=_PREFETCH_POLICIES,
        )
