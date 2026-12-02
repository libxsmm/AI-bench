import math

from backends.utils.cutile_xpu_utils.matmul import ConstInt
from backends.utils.cutile_xpu_utils.matmul import _mma_fp32
import cuda.tile as ct
import torch
from torch import nn
from torch.nn.functional import pad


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
            scores = _mma_fp32(q, k, scores)
        else:
            scores = ct.mma(q, k, scores)
        scores = scores * scale
        if keys % tn:
            valid = chunk * tn + ct.arange(tn, dtype=ct.int32) < keys
            scores = ct.where(valid, scores, -float("inf"))
        next_max = ct.maximum(max_score, ct.max(scores, axis=1, keepdims=True))
        weights = ct.exp(scores - next_max)
        rescale = ct.exp(max_score - next_max)
        total = total * rescale + ct.sum(weights, axis=1, keepdims=True)
        acc = acc * rescale

        v = ct.load(
            V, (head, chunk, 0), (1, tn, value_dim), padding_mode=ct.PaddingMode.ZERO
        )
        v = v.reshape((tn, value_dim))
        if Q.dtype == ct.float32:
            acc = _mma_fp32(weights, v, acc)
        else:
            acc = ct.mma(weights.astype(Q.dtype), v, acc)
        max_score = next_max

    out = (acc / total).reshape((1, tm, value_dim)).astype(output.dtype)
    ct.store(output, (head, row, 0), out)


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
        if queries <= 16:
            tm, tn, threads = 16, 16, 64
        else:
            tn = 128
            if (
                Q.dtype == torch.bfloat16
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
                    head_dim,
                    value_dim,
                    tm,
                    tn,
                    1.0 / math.sqrt(head_dim),
                ),
            )
        return out.view(batch, heads, q.shape[1], value_dim)[:, :, :queries, :]
