"""Fit each native NVFP4 block scale offline to reduce weight reconstruction error."""

import torch
import triton
import triton.language as tl
from torchao.prototype.mx_formats.kernels import convert_fp32_to_fp4_packed
from torchao.prototype.mx_formats.utils import to_blocked


@triton.jit
def _fit(W, Global, Codes, Scales, Groups, B: tl.constexpr):
    group = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, 16)
    valid = group < Groups
    value = tl.load(W + group[:, None] * 16 + col[None, :], valid[:, None], 0).to(tl.float32)
    alpha = tl.load(Global)
    peak = tl.max(tl.abs(value), 1)
    initial = tl.clamp(peak / (6.0 * alpha), 0.001953125, 448.).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    best = initial
    best_error = tl.full((B,), float("inf"), tl.float32)
    # Adjacent positive E4M3 codes enumerate representable scales, including
    # the conventional absmax scale. This changes no runtime data structures.
    for delta in tl.static_range(-7, 6):
        raw = tl.minimum(tl.maximum(initial.to(tl.int32) + delta, 1), 126).to(tl.uint8)
        scale = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32) * alpha
        magnitude = tl.abs(tl.div_rn(value, scale[:, None]))
        # Nearest representable E2M1 magnitude. Midpoint ties have equal squared error.
        q = (0.5 * ((magnitude >= 0.25).to(tl.float32) + (magnitude >= 0.75).to(tl.float32)
                    + (magnitude >= 1.25).to(tl.float32) + (magnitude >= 1.75).to(tl.float32))
             + (magnitude >= 2.5).to(tl.float32) + (magnitude >= 3.5).to(tl.float32)
             + 2.0 * (magnitude >= 5.0).to(tl.float32))
        diff = tl.abs(value) - q * scale[:, None]
        error = tl.sum(diff * diff, 1)
        best = tl.where(error < best_error, raw, best)
        best_error = tl.minimum(error, best_error)
    scale = best.to(tl.float8e4nv, bitcast=True).to(tl.float32) * alpha
    normalized = tl.div_rn(value, scale[:, None])
    code = convert_fp32_to_fp4_packed(normalized.reshape(B, 8, 2).split())
    tl.store(Codes + group[:, None] * 8 + tl.arange(0, 8)[None, :], code, valid[:, None])
    tl.store(Scales + group, best, valid)


def pack_fitted(weight):
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or any(n % 64 for n in weight.shape):
        raise ValueError("expected a 64-aligned BF16 projection")
    weight = weight.cuda().contiguous()
    rows, width = weight.shape
    alpha = (weight.abs().amax().float() / (6 * 448)).clamp_min(1e-12).reshape(1)
    codes = torch.empty(rows, width // 2, device=weight.device, dtype=torch.uint8)
    scales = codes.new_empty(rows, width // 16)
    groups = scales.numel()
    _fit[(triton.cdiv(groups, 32),)](weight, alpha, codes, scales, groups, 32, enable_fp_fusion=False)
    blocks = to_blocked(scales.view(torch.float8_e4m3fn)).flatten()
    return {"codes": codes.cpu(), "blocks": blocks.cpu(), "scale": alpha.cpu()}
