from cutile_xpu_utils import linear
from cutile_xpu_utils.elementwise import relu
from torch import nn


def _relu_divide(value, _dtype, args):
    (divisor,) = args
    return relu(value) / divisor


class Model(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        return linear(
            x,
            self.linear,
            post_op=_relu_divide,
            post_op_args=(self.divisor,),
            prefer_unrolled_k=True,
            prefetch_lookahead=(2, 1),
            load_tile_a=(32, 16),
            prefetch_tiles=((16, 16), (32, 16)),
        )
