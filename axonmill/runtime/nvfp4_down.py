"""Fuse SwiGLU, BF16 rounding, and swizzled activation quantization for the down projection."""

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file
from torchao.prototype.mx_formats.kernels import convert_fp32_to_fp4_packed
from triton.language.extra.cuda import libdevice

from .blockscaled_matmul import Matmul


@triton.jit
def _encode(Pair, Codes, Scales, Rows, Physical, Width: tl.constexpr, Gain: tl.constexpr,
            T: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0) * T + tl.arange(0, T)
    col = tl.program_id(1) * C + tl.arange(0, C)
    offset = row[:, None] * (2 * Width) + col[None, :]
    active = (row[:, None] < Rows) & (col[None, :] < Width)
    gate = tl.load(Pair + offset, active, 0).to(tl.float32)
    up = tl.load(Pair + offset + Width, active, 0).to(tl.float32)
    silu = libdevice.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
    value = ((silu * up).to(tl.bfloat16).to(tl.float32) * Gain).reshape(T, C // 16, 16)
    peak = tl.max(tl.abs(value), 2)
    # FP8's smallest positive subnormal is 2^-9. A zero group encodes to zero.
    scale = tl.clamp(peak * (1.0 / 6.0), 0.001953125, 448.).to(tl.float8e4nv)
    norm = tl.div_rn(value, scale.to(tl.float32)[:, :, None])
    codes = convert_fp32_to_fp4_packed(norm.reshape(T, C // 2, 2).split())
    byte = tl.program_id(1) * (C // 2) + tl.arange(0, C // 2)
    tl.store(Codes + row[:, None] * (Width // 2) + byte[None, :], codes,
             (row[:, None] < Physical) & (byte[None, :] < Width // 2))
    group = tl.program_id(1) * (C // 16) + tl.arange(0, C // 16)
    address = ((row[:, None] // 128 * (Width // 64) + group[None, :] // 4) * 512
               + (row[:, None] % 32) * 16 + ((row[:, None] % 128) // 32) * 4 + group[None, :] % 4)
    raw = scale.to(tl.uint8, bitcast=True)
    tl.store(Scales + address, tl.where(row[:, None] < Rows, raw, 0), group[None, :] < Width // 16)


def encode(pair, gain):
    width = pair.size(-1) // 2
    rows = pair.numel() // (2 * width)
    physical = triton.cdiv(rows, 16) * 16
    padded = triton.cdiv(rows, 128) * 128
    codes = torch.empty((physical, width // 2), dtype=torch.uint8, device=pair.device)
    scales = codes.new_empty(padded * (width // 16))
    _encode[(padded // 8, triton.cdiv(width, 256))](
        pair, codes, scales, rows, physical, width, gain, 8, 256, enable_fp_fusion=False)
    return codes, scales


class Down:
    def __init__(self, matmul, weight, scales, alpha, gain, minimum_rows):
        self.matmul, self.weight, self.scales = matmul, weight, scales
        self.alpha = alpha / gain
        self.gain, self.minimum_rows = gain, minimum_rows

    def __call__(self, pair):
        codes, scales = encode(pair, self.gain)
        width = codes.size(1) * 2
        out = pair.new_empty(codes.size(0), self.weight.size(0))
        self.matmul.project(codes, self.weight, scales, self.scales, self.alpha, width, out)
        return out[:pair.numel() // (2 * width)].view(*pair.shape[:-1], self.weight.size(0))


def bind(model, root, stage):
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("NVFP4 down projection requires the validated SM120 target")
    data = load_file(str(root / "down_nvfp4.safetensors"), device="cuda")
    matmul = Matmul(root / "libnvfp4_matmul.so")
    for name in stage["names"]:
        mlp = model.get_submodule(name)
        weight = data[name + ".codes"]
        if not isinstance(mlp.down_proj, torch.nn.Linear) or mlp.down_proj.weight.shape != (
                weight.size(0), weight.size(1) * 2):
            raise ValueError("down projection shape differs from the packed checkpoint")
        mlp.nvfp4_down = Down(matmul, weight, data[name + ".blocks"], data[name + ".scale"].item(),
                              stage["gain"], stage["minimum_rows"])
    return dict(operator="nvfp4-swiglu-down", layers=len(stage["names"]), minimum_rows=stage["minimum_rows"])
