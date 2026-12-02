"""Triton lowering for Qwen RMS normalization with direct or unit-offset weights."""

from types import MethodType
import torch
import triton
import triton.language as tl


@triton.jit
def _affine(X, Inv, Gain, Out, N: tl.constexpr, BLOCK: tl.constexpr, ROUND_BEFORE_GAIN: tl.constexpr = False):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + i, i < N, 0).to(tl.float32)
    gain = tl.load(Gain + i, i < N, 0)
    inv = tl.load(Inv + row)
    y = x * inv
    if ROUND_BEFORE_GAIN and X.dtype.element_ty != tl.float32:
        y = y.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
    scaled = y * gain
    if ROUND_BEFORE_GAIN and X.dtype.element_ty != tl.float32:
        scaled = scaled.to(X.dtype.element_ty, fp_downcast_rounding="rtne")
    tl.store(Out + row * N + i, scaled, i < N)


@triton.jit
def _rms(X, Gain, Out, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr, ROUND_BEFORE_GAIN: tl.constexpr = False):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + i, i < N, 0).to(tl.float32)
    gain = tl.load(Gain + i, i < N, 0)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    y = x * inv
    if ROUND_BEFORE_GAIN and X.dtype.element_ty != tl.float32:
        y = y.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
    scaled = y * gain
    if ROUND_BEFORE_GAIN and X.dtype.element_ty != tl.float32:
        scaled = scaled.to(X.dtype.element_ty, fp_downcast_rounding="rtne")
    tl.store(Out + row * N + i, scaled, i < N)


def bind(model, root, stage):
    count = 0
    for layer in model.modules():
        name = type(layer).__name__
        if name == "Qwen3_5RMSNorm":
            gain = (1.0 + layer.weight.detach().float()).contiguous()
            eps = layer.eps
        elif name == "Qwen3RMSNorm":
            gain = layer.weight.detach().contiguous()
            eps = layer.variance_epsilon
        else:
            continue

        def forward(self, x, gain=gain, eps=eps, round_first=name == "Qwen3RMSNorm"):
            if stage.get("fuse_reduction"):
                x = x.contiguous()
                out = torch.empty_like(x)
                width = x.shape[-1]
                _rms[(x.numel() // width,)](
                    x,
                    gain,
                    out,
                    width,
                    eps,
                    triton.next_power_of_2(width),
                    ROUND_BEFORE_GAIN=round_first, enable_fp_fusion=False,
                )
                return out
            # Retain the framework's reduction order and reciprocal sqrt semantics.
            inv = torch.rsqrt(x.float().pow(2).mean(-1) + eps).contiguous()
            x = x.contiguous()
            y = torch.empty_like(x)
            width = x.shape[-1]
            _affine[(x.numel() // width,)](
                x,
                inv,
                gain,
                y,
                width,
                triton.next_power_of_2(width),
                ROUND_BEFORE_GAIN=round_first, enable_fp_fusion=False,
            )
            return y

        layer.forward = MethodType(forward, layer)
        count += 1
    if not count:
        raise ValueError("no compatible Qwen RMSNorm matched")
    return {
        "operator": "rms-fused" if stage.get("fuse_reduction") else "rms-affine",
        "backend": "triton",
        "bound_layers": count,
    }
