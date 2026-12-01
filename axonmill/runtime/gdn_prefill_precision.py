"""Share the prefill input encoding and pack the gated recurrent output directly for GEMM."""

import torch
import triton
import triton.language as tl

from .fp8 import _encode


def input_pair(layer, hidden):
    width = hidden.size(-1)
    rows = hidden.numel() // width
    physical = triton.cdiv(rows, 16) * 16
    encoded = torch.empty(physical, width, device=hidden.device, dtype=torch.float8_e4m3fn)
    _encode[(triton.cdiv(encoded.numel(), 512),)](hidden.contiguous(), encoded.view(torch.uint8),
                                                  hidden.numel(), encoded.numel(), 512)
    return tuple(proj.project_encoded(encoded, rows, hidden.shape[:-1], hidden.dtype)
                 for proj in (layer.in_proj_qkv, layer.in_proj_z))


@triton.jit
def _gated_encode(Core, Gate, Weight, Codes, Real, Physical, Dim: tl.constexpr,
                  Eps: tl.constexpr, B: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    idx = row[:, None] * Dim + col[None, :]
    valid = (row[:, None] < Real) & (col[None, :] < Dim)
    x = tl.load(Core + idx, valid, 0).to(tl.float32)
    gate = tl.load(Gate + idx, valid, 0).to(tl.float32)
    weight = tl.load(Weight + col, col < Dim, 0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, 1) / Dim + Eps)
    norm = x * inv[:, None] * weight[None, :]
    activation = (norm * gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    code = tl.clamp(4 * activation, -448., 448.).to(tl.float8e4nv)
    tl.store(Codes + idx, code.to(tl.uint8, bitcast=True), (row[:, None] < Physical) & (col[None, :] < Dim))


def encode_output(core, gate, norm):
    batch, length, heads, dim = core.shape
    rows = batch * length
    physical = triton.cdiv(rows, 16) * 16
    encoded = torch.empty((physical, heads * dim), device=core.device, dtype=torch.float8_e4m3fn)
    _gated_encode[(triton.cdiv(physical * heads, 16),)](
        core.contiguous(), gate.contiguous(), norm.weight, encoded.view(torch.uint8),
        rows * heads, physical * heads, dim, norm.eps, 16, triton.next_power_of_2(dim), num_warps=16)
    return encoded


def project_output(layer, core, gate):
    encoded = encode_output(core, gate, layer.norm)
    batch, length = core.shape[:2]
    return layer.out_proj.project_encoded(encoded, batch * length, (batch, length), core.dtype)
