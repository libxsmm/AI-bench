from torch import nn

from .elementwise import relu
from .matmul import linear


def _relu_post_op(value, _dtype, _args):
    return relu(value)


class MLP(nn.Module):
    def __init__(self, input_size, layer_sizes, output_size):
        super().__init__()
        layers = []
        for width in layer_sizes:
            layers.extend((nn.Linear(input_size, width), nn.ReLU()))
            input_size = width
        layers.append(nn.Linear(input_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        for index in range(0, len(self.network) - 1, 2):
            x = linear(x, self.network[index], post_op=_relu_post_op)
        return linear(x, self.network[-1])
