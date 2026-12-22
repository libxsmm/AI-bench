import torch
from torch import nn

from .common import block_io_cols
from .common import block_io_operand
from .elementwise import relu
from .matmul import TileConfig
from .matmul import launch_linears
from .matmul import linear

# Chains of equal-width hidden layers, tuned on B70 for 512-2048 wide layers.
_FIRST = TileConfig(128, 128, 64, 256)
_MIDDLE = TileConfig(32, 64, 32, 32)
_LAST = TileConfig(128, 256, 32, 256)


def _relu_post_op(value, _dtype, _args):
    return relu(value)


def _is_narrow_chain(rows, hidden, last) -> bool:
    width = hidden[0].out_features
    elem = rows.element_size()
    return (
        elem == 2
        and len(hidden) >= 2
        and rows.shape[1] == hidden[0].in_features
        and rows.shape[0] >= 512
        and 512 <= width <= 2048
        and all(layer.out_features == width for layer in hidden)
        and min(rows.shape[1], last.out_features) >= 4 * width
        and all(
            block_io_cols(n, elem) == n
            for n in (rows.shape[1], width, last.out_features)
        )
        and all(layer.weight.is_contiguous() for layer in (*hidden, last))
    )


def _narrow_chain(rows, hidden, last, *, autotune_prefetch=False):
    """Reuse two hidden buffers and one launch configuration per layer group."""
    rows = block_io_operand(rows, rows.shape[1])
    current = rows.new_empty((rows.shape[0], hidden[0].out_features))
    spare = rows.new_empty(current.shape)
    output = rows.new_empty((rows.shape[0], last.out_features))
    stream = torch.xpu.current_stream()
    autotune_fp16 = autotune_prefetch and rows.dtype == torch.float16
    launch_linears(
        stream,
        _relu_post_op,
        _FIRST,
        [(rows, hidden[0], current)],
        autotune_prefetch=autotune_fp16,
    )
    calls = []
    for layer in hidden[1:]:
        calls.append((current, layer, spare))
        current, spare = spare, current
    launch_linears(
        stream, _relu_post_op, _MIDDLE, calls, autotune_prefetch=autotune_fp16
    )
    launch_linears(
        stream,
        None,
        _LAST,
        [(current, last, output)],
        autotune_prefetch=autotune_prefetch,
    )
    return output


class MLP(nn.Module):
    autotune_narrow_prefetch = False

    def __init__(self, input_size, layer_sizes, output_size):
        super().__init__()
        layers = []
        for width in layer_sizes:
            layers.extend((nn.Linear(input_size, width), nn.ReLU()))
            input_size = width
        layers.append(nn.Linear(input_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        *hidden, last = list(self.network)[::2]
        rows = x.reshape(-1, x.shape[-1])
        if hidden and _is_narrow_chain(rows, hidden, last):
            output = _narrow_chain(
                rows, hidden, last, autotune_prefetch=self.autotune_narrow_prefetch
            )
            return output.reshape(*x.shape[:-1], last.out_features)
        for layer in hidden:
            x = linear(x, layer, post_op=_relu_post_op)
        return linear(x, last)
