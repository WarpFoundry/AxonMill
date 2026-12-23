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
                  Eps: tl.constexpr, B: tl.constexpr, D: tl.constexpr, Heads: tl.constexpr = 1, Gap: tl.constexpr = 0):
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    idx = row[:, None] * Dim + col[None, :]
    valid = (row[:, None] < Real) & (col[None, :] < Dim)
    x = tl.load(Core + idx, valid, 0).to(tl.float32)
    gate_idx = idx + (row // Heads * Gap)[:, None]
    gate = tl.load(Gate + gate_idx, valid, 0).to(tl.float32)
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
    # Use the module's reduction and BF16 rounding before encoding. Even one
    # changed rounding tie can select a different FP8 code.
    gated = norm(core.reshape(-1, dim), gate.reshape(-1, dim)).contiguous()
    _encode[(triton.cdiv(encoded.numel(), 512),)](
        gated, encoded.view(torch.uint8), gated.numel(), encoded.numel(), 512)
    return encoded


def project_output(layer, core, gate):
    encoded = encode_output(core, gate, layer.norm)
    batch, length = core.shape[:2]
    return layer.out_proj.project_encoded(encoded, batch * length, (batch, length), core.dtype)
