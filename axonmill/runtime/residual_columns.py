"""Encode selected SwiGLU residual channels in the same native FP4 projection."""

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file
from torchao.prototype.mx_formats.kernels import convert_fp32_to_fp4_packed
from triton.language.extra.cuda import libdevice

from .blockscaled_matmul import Matmul


@triton.jit
def _compress(x, T: tl.constexpr, C: tl.constexpr):
    scale = tl.clamp(tl.max(tl.abs(x), 2) * (1.0 / 6.0), 0.001953125, 448.0).to(tl.float8e4nv)
    normalized = tl.div_rn(x, scale.to(tl.float32)[:, :, None])
    return convert_fp32_to_fp4_packed(normalized.reshape(T, C // 2, 2).split()), scale


@triton.jit
def _pack_pair(
    Pair,
    Pick,
    Codes,
    Scales,
    Rows,
    Physical,
    K: tl.constexpr,
    Extra: tl.constexpr,
    T: tl.constexpr,
    C: tl.constexpr,
):
    row = tl.program_id(0) * T + tl.arange(0, T)
    first = tl.program_id(1) * C
    cols = first + tl.arange(0, C)
    stride: tl.constexpr = K + 2 * Extra
    if first >= K:
        idx = tl.load(Pick + ((cols - K) % Extra) // 16) * 16 + cols % 16
    else:
        idx = cols
    in_off = row[:, None] * (2 * K) + idx[None, :]
    g = tl.load(Pair + in_off, row[:, None] < Rows, 0).to(tl.float32)
    u = tl.load(Pair + in_off + K, row[:, None] < Rows, 0).to(tl.float32)
    silu = libdevice.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    x = ((silu * u).to(tl.bfloat16).to(tl.float32) * 16.0).reshape(T, C // 16, 16)
    codes, scale = _compress(x, T, C)
    if first >= K + Extra:
        hi, lo = tl.inline_asm_elementwise(
            asm="""{ .reg .b8 s,b,c,d; .reg .b32 p; .reg .f16 h,l;
            mov.b32 {s,b,c,d}, $2; cvt.rn.f16x2.e2m1x2 p, s;
            mov.b32 {l,h}, p; cvt.f32.f16 $0,h; cvt.f32.f16 $1,l; }""",
            constraints="=f,=f,r",
            args=[codes.to(tl.uint32)],
            dtype=(tl.float32, tl.float32),
            is_pure=True,
            pack=1,
        )
        reconstructed = tl.join(hi, lo).reshape(T, C // 16, 16) * scale.to(tl.float32)[:, :, None]
        codes, scale = _compress((x - reconstructed).to(tl.bfloat16).to(tl.float32), T, C)
    byte = first // 2 + tl.arange(0, C // 2)
    tl.store(Codes + row[:, None] * (stride // 2) + byte[None, :], codes, row[:, None] < Physical)
    group = first // 16 + tl.arange(0, C // 16)
    address = (
        (row[:, None] // 128 * (stride // 64) + group[None, :] // 4) * 512
        + row[:, None] % 32 * 16
        + row[:, None] % 128 // 32 * 4
        + group[None, :] % 4
    )
    tl.store(Scales + address, tl.where(row[:, None] < Rows, scale.to(tl.uint8, bitcast=True), 0))


def encode(pair, groups, tile=128, buffer=None):
    m = pair.numel() // pair.size(-1)
    k = pair.size(-1) // 2
    extra = groups.numel() * 16
    if extra % tile or k % tile:
        raise ValueError("channel count must cover complete encoder tiles")
    width = k + 2 * extra
    n = triton.cdiv(m, 16) * 16
    h = triton.cdiv(m, 128) * 128
    if buffer is None:
        codes = pair.new_empty((n, width // 2), dtype=torch.uint8)
        scales = codes.new_empty(h * (width // 16))
    else:
        codes = buffer("residual_fp4_codes", (n, width // 2), torch.uint8)
        scales = buffer("residual_fp4_scales", (h * (width // 16),), torch.uint8)
    _pack_pair[(h // 8, width // tile)](
        pair, groups, codes, scales, m, n, k, extra, 8, tile, enable_fp_fusion=False
    )
    return codes, scales


def projection(matmul, weight, scales, alpha, groups):
    def call(pair, buffer=None):
        a, s = encode(pair, groups, buffer=buffer)
        shape = (a.size(0), weight.size(0))
        y = pair.new_empty(shape) if buffer is None else buffer("residual_fp4_output", shape, pair.dtype)
        matmul.project(a, weight, s, scales, alpha / 16.0, 2 * a.size(1), y)
        return y[: pair.numel() // pair.size(-1)].view(*pair.shape[:-1], weight.size(0))

    return call


def bind(model, root, stage):
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("the residual-column layout was measured on SM120")
    data = load_file(root / "residual_columns.safetensors", device="cuda")
    matmul = Matmul(root / "libnvfp4_matmul.so")
    for name in stage["names"]:
        layer = model.get_submodule(name)
        groups, codes, blocks, alpha = (data[name + "." + k] for k in ("groups", "codes", "blocks", "scale"))
        width = layer.down_proj.in_features
        extended = width + 32 * groups.numel()
        if (
            not hasattr(layer, "finish_pair")
            or hasattr(layer, "nvfp4_down")
            or groups.ndim != 1
            or groups.dtype != torch.int32
            or groups.numel() % 8
            or not groups.numel()
            or int(groups.min()) < 0
            or int(groups.max()) >= width // 16
            or groups.unique().numel() != groups.numel()
            or codes.dtype != torch.uint8
            or codes.shape != (layer.down_proj.out_features, extended // 2)
            or width % 128
            or blocks.dtype != torch.float8_e4m3fn
            or blocks.numel() != triton.cdiv(codes.size(0), 128) * 128 * (extended // 16)
        ):
            raise ValueError(f"incompatible fitted SwiGLU layout at {name}")
        op = projection(matmul, codes, blocks, alpha.item(), groups)
        op.minimum_rows = stage["minimum_rows"]
        layer.nvfp4_down = layer.wide_residual_down = op
    return dict(operator="single-gemm-fp4-residual-columns", layers=len(stage["names"]))
