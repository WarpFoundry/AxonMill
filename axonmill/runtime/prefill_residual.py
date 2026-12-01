"""Write a BF16 residual and its normalized FP8 MLP input in one kernel."""

from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit
def _residual_encode(X, Delta, Gain, Residual, Codes, Rows, Width: tl.constexpr,
                     Eps: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, Block)
    offset = row * Width + col
    valid = (row < Rows) & (col < Width)
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    delta = tl.load(Delta + offset, valid, 0).to(tl.float32)
    summed = (x + delta).to(tl.bfloat16)
    tl.store(Residual + offset, summed, valid)
    value = summed.to(tl.float32)
    inv = tl.rsqrt(tl.sum(value * value, 0) / Width + Eps)
    gain = tl.load(Gain + col, col < Width, 0)
    normalized = (value * inv * gain).to(tl.bfloat16).to(tl.float32)
    code = tl.clamp(normalized * 4.0, -448., 448.).to(tl.float8e4nv)
    tl.store(Codes + offset, tl.where(row < Rows, code.to(tl.uint8, bitcast=True), 0), col < Width)


def encode(x, delta, gain, eps):
    rows, width = x.numel() // x.size(-1), x.size(-1)
    physical = triton.cdiv(rows, 16) * 16
    residual = torch.empty_like(x)
    codes = torch.empty((physical, width), device=x.device, dtype=torch.float8_e4m3fn)
    _residual_encode[(physical,)](x, delta, gain, residual, codes.view(torch.uint8), rows, width,
                                  eps, triton.next_power_of_2(width), enable_fp_fusion=False)
    return residual, codes


def project(layer, x, delta):
    residual, codes = encode(x, delta, layer._prefill_gain, layer.post_attention_layernorm.eps)
    rows = x.numel() // x.size(-1)
    pair = layer.mlp.gate_up.project_encoded(codes, rows, x.shape[:-1], x.dtype)
    return residual + layer.mlp.finish_pair(pair)


def bind(model, root, stage):
    path = root / "residual_forward.py"
    count = 0
    for layer in model.modules():
        if type(layer).__name__ != stage["decoder"]:
            continue
        if (layer.post_attention_layernorm.weight.dtype != torch.bfloat16
                or not hasattr(layer.mlp, "finish_pair")
                or not hasattr(layer.mlp.gate_up, "project_encoded")
                or "forward" in vars(layer)):
            raise ValueError("prefill residual requires the original decoder and a fused FP8 MLP")
        scope = dict(type(layer).forward.__globals__)
        exec(compile(path.read_text(), str(path), "exec"), scope)
        layer.register_buffer("_prefill_gain", 1 + layer.post_attention_layernorm.weight.detach().float(), persistent=False)
        layer.prefill_residual = MethodType(project, layer)
        layer.forward = MethodType(scope["forward"], layer)
        count += 1
    if not count:
        raise ValueError("no compatible residual blocks")
    return dict(operator="prefill-residual-encode", bound_layers=count)
