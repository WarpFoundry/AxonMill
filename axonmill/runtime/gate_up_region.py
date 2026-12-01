"""Fuse two BF16 projections and the gated activation into one GPU launch."""

from types import MethodType


import torch
import triton
import triton.language as tl
from transformers.activations import ACT2FN

from .mlp_contract import plain_call, standard_mlp


@triton.jit
def _gate_up(
    X,
    Gate,
    Up,
    Y,
    rows,
    width: tl.constexpr,
    channels: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = tl.full((BM, BN), 0, tl.float32)
    b = tl.full((BM, BN), 0, tl.float32)
    for tile in range(tl.cdiv(width, BK)):
        columns = tile * BK + k
        x = tl.load(
            X + m[:, None] * width + columns[None, :],
            (m[:, None] < rows) & (columns[None, :] < width),
            0,
        )
        offset = n[:, None] * width + columns[None, :]
        valid = (n[:, None] < channels) & (columns[None, :] < width)
        a = tl.dot(x, tl.trans(tl.load(Gate + offset, valid, 0)), a)
        b = tl.dot(x, tl.trans(tl.load(Up + offset, valid, 0)), b)
    # Keep the intermediate BF16 boundaries used by the reference linear and SiLU.
    gate = a.to(tl.bfloat16).to(tl.float32)
    activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    product = activated * b.to(tl.bfloat16).to(tl.float32)
    tl.store(
        Y + m[:, None] * channels + n[None, :],
        product,
        (m[:, None] < rows) & (n[None, :] < channels),
    )


def forward(layer, x):
    hidden = x
    gate = layer.gate_proj.weight
    up = layer.up_proj.weight
    width = hidden.shape[-1]
    rows = hidden.numel() // width
    channels = gate.shape[0]
    output = hidden.new_empty((*hidden.shape[:-1], channels))
    _gate_up[(triton.cdiv(rows, 16), triton.cdiv(channels, 64))](
        hidden.contiguous(),
        gate,
        up,
        output,
        rows,
        width,
        channels,
        16,
        64,
        64,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return layer.down_proj(output)


def bind(model, root, stage):
    matched = 0
    for layer in model.modules():
        if type(getattr(layer, "act_fn", None)) not in (torch.nn.SiLU, type(ACT2FN["silu"])):
            continue
        linears = [getattr(layer, k, None) for k in ("gate_proj", "up_proj")]
        if not all(
            type(p) is torch.nn.Linear
            and p.bias is None
            and plain_call(p)
            and p.weight.dtype == torch.bfloat16
            and p.weight.is_contiguous()
            for p in linears
        ):
            continue
        if (
            not hasattr(layer, "down_proj")
            or linears[0].weight.shape != linears[1].weight.shape
            or not plain_call(layer.act_fn)
            or not standard_mlp(layer)
        ):
            continue
        layer.forward = MethodType(forward, layer)
        matched += 1
    if not matched:
        raise ValueError("no compatible BF16 SiLU-gated projection pair")
    return {
        "operator": "triton-gate-up-region",
        "bound_layers": matched,
        "tile": [16, 64, 64],
    }
