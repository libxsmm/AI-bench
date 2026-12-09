import cuda.tile as ct
import torch

from .common import StaticArray
from .common import block_io_cols
from .common import block_io_operand
from .common import enable_prefetch_autotuning


def _load_rows(X, row, chunk, height, size):
    values = ct.load(
        X, index=(row, chunk), shape=(height, size), padding_mode=ct.PaddingMode.ZERO
    )
    return ct.astype(values, ct.float32)


def _load_logits(X, row, chunk, height, size, width):
    values = _load_rows(X, row, chunk, height, size)
    if width % size:
        cols = chunk * size + ct.arange(size, dtype=ct.int32)
        values = ct.where(cols < width, values, -float("inf"))
    return values


@ct.kernel
def _softmax_kernel(
    X: StaticArray,
    Y: StaticArray,
    width: ct.Constant[int],
    height: ct.Constant[int],
    size: ct.Constant[int],
    log: ct.Constant[bool],
):
    row = ct.bid(0)
    chunks = ct.cdiv(width, size)
    if chunks == 1:
        values = _load_logits(X, row, 0, height, size, width)
        centered = values - ct.max(values, axis=1, keepdims=True)
        exp = ct.exp(centered)
        total = ct.sum(exp, axis=1, keepdims=True)
        if log:
            out = centered - ct.log(total)
        else:
            out = exp / total
        ct.store(Y, index=(row, 0), tile=ct.astype(out, Y.dtype))
    else:
        maxes = ct.full((height, size), -float("inf"), ct.float32)
        for chunk in range(chunks):
            values = _load_logits(X, row, chunk, height, size, width)
            maxes = ct.maximum(maxes, values, propagate_nan=True)
        row_max = ct.max(maxes, axis=1, keepdims=True)
        sums = ct.full((height, size), 0, ct.float32)
        for chunk in range(chunks):
            values = _load_logits(X, row, chunk, height, size, width)
            sums = sums + ct.exp(values - row_max)
        total = ct.sum(sums, axis=1, keepdims=True)
        if log:
            norm = ct.log(total)
        else:
            norm = 1.0 / total
        for chunk in range(chunks):
            values = _load_logits(X, row, chunk, height, size, width)
            centered = values - row_max
            if log:
                out = centered - norm
            else:
                out = ct.exp(centered) * norm
            ct.store(Y, index=(row, chunk), tile=ct.astype(out, Y.dtype))


@ct.kernel
def _norm_kernel(
    X: StaticArray,
    Y: StaticArray,
    width: ct.Constant[int],
    height: ct.Constant[int],
    size: ct.Constant[int],
    l2: ct.Constant[bool],
):
    row = ct.bid(0)
    chunks = ct.cdiv(width, size)
    sums = ct.full((height, size), 0.0, ct.float32)
    for chunk in range(chunks):
        values = _load_rows(X, row, chunk, height, size)
        if l2:
            sums = sums + values * values
        else:
            sums = sums + ct.abs(values)
    total = ct.sum(sums, axis=1, keepdims=True)
    if l2:
        denominator = ct.sqrt(total)
    else:
        denominator = total / width
    denominator = ct.astype(ct.astype(denominator, X.dtype), ct.float32)
    for chunk in range(chunks):
        values = _load_rows(X, row, chunk, height, size)
        ct.store(Y, index=(row, chunk), tile=ct.astype(values / denominator, Y.dtype))


def _apply_rows(
    kernel, x: torch.Tensor, dim: int, mode: bool, *, autotune_prefetch: bool = False
) -> torch.Tensor:
    if not x.numel():
        return torch.empty_like(x)
    moved = x.movedim(dim, -1)
    width = moved.shape[-1]
    rows = moved.reshape(-1, width)
    padded = block_io_operand(rows, block_io_cols(width, x.element_size()))
    out = torch.empty_like(padded)
    height = 8
    options = {"block_threads": 128}
    if autotune_prefetch:
        enable_prefetch_autotuning(options)
    with ct.backend_options(options):
        ct.launch(
            torch.xpu.current_stream(),
            (ct.cdiv(rows.shape[0], height), 1, 1),
            kernel,
            (padded, out, width, height, 512, mode),
        )
    return out[:, :width].reshape(moved.shape).movedim(-1, dim)


def softmax(
    x: torch.Tensor, dim: int, *, log: bool = False, autotune_prefetch: bool = False
) -> torch.Tensor:
    return _apply_rows(
        _softmax_kernel, x, dim, log, autotune_prefetch=autotune_prefetch
    )


def norm(
    x: torch.Tensor, dim: int, *, l2: bool = False, autotune_prefetch: bool = False
) -> torch.Tensor:
    return _apply_rows(_norm_kernel, x, dim, l2, autotune_prefetch=autotune_prefetch)
