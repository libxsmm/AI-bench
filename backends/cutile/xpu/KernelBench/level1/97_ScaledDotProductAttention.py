import math

import cuda.tile as ct
from cutile_xpu_utils.common import ConstInt
from cutile_xpu_utils.common import StaticArray
from cutile_xpu_utils.common import mma_fp32
import torch
from torch import nn
from torch.nn.functional import pad

FLAT_QUERIES = 16
FLAT_KEYS = 128


def _softmax_update(scores, max_score, total):
    """Online softmax step on log2-scaled scores."""
    next_max = ct.maximum(max_score, ct.max(scores, axis=1, keepdims=True))
    weights = ct.exp2(scores - next_max)
    rescale = ct.exp2(max_score - next_max)
    total = total * rescale + ct.sum(weights, axis=1, keepdims=True)
    return weights, rescale, next_max, total


@ct.kernel
def _attention(
    Q,
    K,
    V,
    output,
    keys: ConstInt,
    head_dim: ConstInt,
    value_dim: ConstInt,
    tm: ConstInt,
    tn: ConstInt,
    scale: ct.Constant[float],
):
    row = ct.bid(0)
    head = ct.bid(1)
    q = ct.load(Q, (head, row, 0), (1, tm, head_dim), padding_mode=ct.PaddingMode.ZERO)
    q = q.reshape((tm, head_dim))
    max_score = ct.full((tm, 1), -float("inf"), ct.float32)
    total = ct.full((tm, 1), 0.0, ct.float32)
    acc = ct.full((tm, value_dim), 0.0, ct.float32)

    for chunk in range(ct.cdiv(keys, tn)):
        k = ct.load(
            K,
            (head, 0, chunk),
            (1, head_dim, tn),
            order=(0, 2, 1),
            padding_mode=ct.PaddingMode.ZERO,
        ).reshape((head_dim, tn))
        scores = ct.full((tm, tn), 0.0, ct.float32)
        if Q.dtype == ct.float32:
            scores = mma_fp32(q, k, scores)
        else:
            scores = ct.mma(q, k, scores)
        scores = scores * scale
        if keys % tn:
            valid = chunk * tn + ct.arange(tn, dtype=ct.int32) < keys
            scores = ct.where(valid, scores, -float("inf"))
        weights, rescale, max_score, total = _softmax_update(scores, max_score, total)
        acc = acc * rescale

        v = ct.load(
            V, (head, chunk, 0), (1, tn, value_dim), padding_mode=ct.PaddingMode.ZERO
        )
        v = v.reshape((tn, value_dim))
        if Q.dtype == ct.float32:
            acc = mma_fp32(weights, v, acc)
        else:
            acc = ct.mma(weights.astype(Q.dtype), v, acc)

    out = (acc / total).reshape((1, tm, value_dim)).astype(output.dtype)
    ct.store(output, (head, row, 0), out)


@ct.kernel
def _attention_flat(
    Q: StaticArray,
    K: StaticArray,
    V: StaticArray,
    output: StaticArray,
    query_tiles: ConstInt,
    key_tiles: ConstInt,
    head_dim: ConstInt,
    value_dim: ConstInt,
    scale: ct.Constant[float],
):
    head = ct.bid(1)
    row = head * query_tiles + ct.bid(0)
    q = ct.load(Q, (row, 0), (FLAT_QUERIES, head_dim), padding_mode=ct.PaddingMode.ZERO)
    max_score = ct.full((FLAT_QUERIES, 1), -float("inf"), ct.float32)
    total = ct.full((FLAT_QUERIES, 1), 0.0, ct.float32)
    acc = ct.full((FLAT_QUERIES, value_dim), 0.0, ct.float32)
    for chunk in range(key_tiles):
        key_row = head * key_tiles + chunk
        k = ct.load(
            K,
            (0, key_row),
            (head_dim, FLAT_KEYS),
            order=(1, 0),
            padding_mode=ct.PaddingMode.ZERO,
        )
        scores = ct.mma(q, k, ct.full((FLAT_QUERIES, FLAT_KEYS), 0.0, ct.float32))
        weights, rescale, max_score, total = _softmax_update(
            scores * scale, max_score, total
        )
        v = ct.load(
            V, (key_row, 0), (FLAT_KEYS, value_dim), padding_mode=ct.PaddingMode.ZERO
        )
        acc = ct.mma(weights.astype(Q.dtype), v, acc * rescale)
    ct.store(output, (row, 0), (acc / total).astype(output.dtype))


def _tile_dim(size: int) -> int:
    return 1 << (size - 1).bit_length()


def _pack_sequence(x: torch.Tensor, tile: int) -> torch.Tensor:
    flat = x.flatten(0, 1).contiguous()
    tail = -flat.shape[1] % tile
    return pad(flat, (0, 0, 0, tail)) if tail else flat


class Model(nn.Module):
    def forward(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
    ) -> torch.Tensor:
        batch, heads, queries, head_dim = Q.shape
        keys, value_dim = V.shape[-2:]
        scale = math.log2(math.e) / math.sqrt(head_dim)
        # The flat rows of all heads must fit the 2D block height limit.
        if (
            Q.dtype == torch.bfloat16
            and 32 <= head_dim == _tile_dim(head_dim) <= 64
            and 32 <= value_dim == _tile_dim(value_dim) <= 64
            and queries >= 64
            and keys >= 256
            and queries % FLAT_QUERIES == keys % FLAT_KEYS == 0
            and batch * heads * max(queries, keys) <= 2**24
            and all(t.is_contiguous() and t.data_ptr() % 64 == 0 for t in (Q, K, V))
        ):
            query_tiles, key_tiles = queries // FLAT_QUERIES, keys // FLAT_KEYS
            q, k = Q.view(-1, head_dim), K.view(-1, head_dim)
            v = V.view(-1, value_dim)
            out = Q.new_empty((q.shape[0], value_dim))
            with ct.backend_options({"block_threads": 16}):
                ct.launch(
                    torch.xpu.current_stream(),
                    (query_tiles, batch * heads, 1),
                    _attention_flat,
                    (q, k, v, out, query_tiles, key_tiles, head_dim, value_dim, scale),
                )
            return out.view(batch, heads, queries, value_dim)
        if queries <= 16:
            tm, tn, threads = 16, 16, 64
        else:
            tn = 128
            if (
                Q.element_size() == 2
                and keys >= tn
                and 32 <= head_dim <= 64
                and 32 <= value_dim <= 64
            ):
                tm, threads = 8, 16
            else:
                tm, threads = 64, 128
        q = _pack_sequence(Q, tm)
        k = _pack_sequence(K, tn)
        v = _pack_sequence(V, tn)
        out = torch.empty(
            (batch * heads, q.shape[1], value_dim), dtype=Q.dtype, device=Q.device
        )
        with ct.backend_options({"block_threads": threads}):
            ct.launch(
                torch.xpu.current_stream(),
                (ct.cdiv(queries, tm), batch * heads, 1),
                _attention,
                (
                    q,
                    k,
                    v,
                    out,
                    keys,
                    _tile_dim(head_dim),
                    _tile_dim(value_dim),
                    tm,
                    tn,
                    scale,
                ),
            )
        return out.view(batch, heads, q.shape[1], value_dim)[:, :, :queries, :]
