"""Compute BF16 output logits directly from groupwise packed INT4 vocabulary rows."""

import torch
from torch import nn
import triton
import triton.language as tl
from safetensors.torch import load_file


@triton.jit
def _weights(W, S, n, k, N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr):
    packed = tl.load(
        W + n[:, None] * (K // 2) + k[None, :] // 2,
        (n[:, None] < N) & (k[None, :] < K),
        0,
    )
    scale = tl.load(
        S + n[:, None] * (K // GROUP) + k[None, :] // GROUP,
        (n[:, None] < N) & (k[None, :] < K),
        0,
    )
    nibble = (packed >> ((k[None, :] % 2) * 4)) & 15
    return ((nibble.to(tl.int32) - 8).to(tl.float32) * scale).to(tl.bfloat16)


@triton.jit
def _small(
    X,
    W,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    w = _weights(W, S, n, k, N, K, GROUP).to(tl.float32)
    for m in tl.static_range(M):
        x = tl.load(X + m * K + k, k < K, 0).to(tl.float32)
        tl.store(Y + m * N + n, tl.sum(w * x[None, :], 1), n < N)


@triton.jit
def _many(
    X,
    W,
    S,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        k = start * BK + tl.arange(0, BK)
        x = tl.load(
            X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0
        )
        acc = tl.dot(x, tl.trans(_weights(W, S, n, k, N, K, GROUP)), acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


class VocabHead(nn.Module):
    def __init__(self, codes, scales, group):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.group = group

    def forward(self, hidden):
        n, half_width = self.codes.shape
        k = 2 * half_width
        rows = hidden.numel() // k
        out = hidden.new_empty((*hidden.shape[:-1], n))
        if rows <= 4:
            _small[(triton.cdiv(n, 8),)](
                hidden.contiguous(),
                self.codes,
                self.scales,
                out,
                rows,
                n,
                k,
                self.group,
                8,
                triton.next_power_of_2(k),
            )
        else:
            _many[(triton.cdiv(rows, 16), triton.cdiv(n, 32))](
                hidden.contiguous(),
                self.codes,
                self.scales,
                out,
                rows,
                n,
                k,
                self.group,
                16,
                32,
                64,
            )
        return out


def bind(model, root, stage):
    original = model.get_output_embeddings()
    weight = model.get_parameter(stage["source_weight"])
    if (
        type(original) is not nn.Linear
        or original.bias is not None
        or original.weight is not weight
    ):
        raise ValueError(
            "the output projection must share the supplied plain embedding parameter"
        )
    packed = load_file(str(root / "vocab-int4.safetensors"), device=str(weight.device))
    if tuple(weight.shape) != (packed["codes"].size(0), 2 * packed["codes"].size(1)):
        raise ValueError("packed vocabulary layout differs from the embedding")
    model.set_output_embeddings(
        VocabHead(packed["codes"], packed["scales"], stage["group"])
    )
    return dict(operator="int4-vocabulary", group=stage["group"], rows=weight.size(0))
