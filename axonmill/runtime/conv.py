"""Channel-parallel causal depthwise convolution on projected B,T,C CUDA data."""

from functools import partial

import torch
import triton
import triton.language as tl


@triton.jit
def _conv(
    X,
    W,
    S,
    Y,
    C: tl.constexpr,
    T: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SS2: tl.constexpr,
    K: tl.constexpr,
    UPDATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bt = tl.program_id(0)
    b = bt // T
    t = bt % T
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(K):
        if UPDATE and k < K - 1:
            value = tl.load(S + b * SS0 + c * SS1 + (k + 1) * SS2, c < C, 0)
        else:
            pos = t + k - (K - 1)
            value = tl.load(X + b * XS0 + c * XS1 + pos * XS2, (c < C) & (pos >= 0), 0)
        if UPDATE:
            tl.store(S + b * SS0 + c * SS1 + k * SS2, value, c < C)
        weight = tl.load(W + c * K + k, c < C, 0)
        acc = tl.fma(value.to(tl.float32), weight.to(tl.float32), acc)
    x = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + bt * C + c, x / (1 + tl.exp(-x)), c < C)


def run(x, weight, state=None):
    b, c, t = x.shape
    y = torch.empty((b, t, c), device=x.device, dtype=x.dtype)
    if x.dtype != torch.bfloat16 or weight.shape[0] != c or not weight.is_contiguous():
        raise ValueError("unsupported depthwise convolution layout")
    if state is not None and (t != 1 or state.shape != (b, c, weight.size(1))):
        raise ValueError("invalid causal convolution state")
    strides = state.stride() if state is not None else (0, 0, 0)
    _conv[(b * t, triton.cdiv(c, 128))](
        x,
        weight,
        x if state is None else state,
        y,
        c,
        t,
        *x.stride(),
        *strides,
        weight.size(1),
        state is not None,
        128,
    )
    return y.transpose(1, 2)


def bind(model, root, stage):
    def prefill(original, x, weight, bias, activation, seq_idx=None):
        if seq_idx is not None or bias is not None or activation not in ("silu", "swish"):
            if original is None:
                raise ValueError("segmented or non-SiLU convolution requires the reference operator")
            return original(x, weight, bias, activation=activation, seq_idx=seq_idx)
        return run(x, weight)

    def update(x, conv_state, weight, bias, activation):
        return run(x, weight, conv_state)

    matches = 0
    for layer in model.modules():
        if not all(
            hasattr(layer, k)
            for k in ("causal_conv1d_fn", "causal_conv1d_update", "conv1d")
        ):
            continue
        if layer.conv1d.bias is not None or layer.activation not in ("silu", "swish"):
            raise ValueError("unsupported causal convolution bias or activation")
        layer.causal_conv1d_fn = partial(prefill, layer.causal_conv1d_fn)
        if not stage.get("prefill_only"):
            layer.causal_conv1d_update = update
        matches += 1
    if not matches:
        raise ValueError("no compatible causal convolutions")
    return {"operator": "triton-causal-conv", "bound_layers": matches}
