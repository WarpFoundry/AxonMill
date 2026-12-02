"""Fuse attention output gating and FP8 encoding on measured prefill shapes."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["T", "Rows"])
def _gate(A, Gate, Inverse, Codes, T, Rows, Heads: tl.constexpr, D: tl.constexpr,
          BatchStride, TimeStride, HeadStride: tl.constexpr,
          Packed: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    channel = tl.program_id(1) * BC + tl.arange(0, BC)
    head = channel // D
    column = channel % D
    width: tl.constexpr = Heads * D
    if Packed:
        index = tl.load(Inverse + row, row < Rows, -1)
        valid = index >= 0
        start = index * TimeStride
    else:
        valid = row < Rows
        start = (row // T) * BatchStride + (row % T) * TimeStride
    y = tl.load(A + start[:, None] + head[None, :] * HeadStride + column[None, :],
                valid[:, None] & (channel[None, :] < width), 0).to(tl.float32)
    g = tl.load(Gate + row[:, None] * (2 * width) + head[None, :] * (2 * D) + column[None, :],
                (row[:, None] < Rows) & (channel[None, :] < width), 0).to(tl.float32)
    sigmoid = libdevice.div_rn(1., 1. + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    product = (y * sigmoid).to(tl.bfloat16).to(tl.float32)
    encoded = tl.clamp(product * 4., -448., 448.).to(tl.float8e4nv)
    tl.store(Codes + row[:, None] * width + channel[None, :], encoded.to(tl.uint8, bitcast=True),
             (row[:, None] < tl.cdiv(Rows, 16) * 16) & (channel[None, :] < width))


@triton.jit(do_not_specialize=["T", "Real"])
def _pack_heads(Q, K, V, Indices, PQ, PK, PV, T, Real, H: tl.constexpr, KV: tl.constexpr,
                D: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    index = tl.load(Indices + row, row < Real, 0)
    lane = (index // T).to(tl.int32)
    time = (index % T).to(tl.int32)
    head = tl.program_id(1)
    d = tl.arange(0, D)
    if head < H:
        src = ((lane * H + head) * T + time) * D
        target = (row * H + head) * D
        x = tl.load(Q + src[:, None] + d[None, :], row[:, None] < Real, 0)
        tl.store(PQ + target[:, None] + d[None, :], x, row[:, None] < Real)
    else:
        src = ((lane * KV + head - H) * T + time) * D
        target = (row * KV + head - H) * D
        k = tl.load(K + src[:, None] + d[None, :], row[:, None] < Real, 0)
        v = tl.load(V + src[:, None] + d[None, :], row[:, None] < Real, 0)
        tl.store(PK + target[:, None] + d[None, :], k, row[:, None] < Real)
        tl.store(PV + target[:, None] + d[None, :], v, row[:, None] < Real)


class PrefillOutput:
    def __init__(self, stage):
        self.dim = stage["dim"]
        self.heads = stage["heads"]
        self.kv_heads = stage["kv_heads"]
        self.bounds = {b: (lo, hi) for b, lo, hi in stage["bounds"]}

    def supports(self, gate):
        if gate.ndim != 4 or gate.dtype != torch.bfloat16:
            return False
        batch, length, h, d = gate.shape
        interval = self.bounds.get(batch)
        return (interval is not None and interval[0] <= length <= interval[1]
                and (h, d) == (self.heads, self.dim)
                and gate.stride() == (length * h * 2*d, h * 2*d, 2*d, 1))

    def encode(self, y, gate, out, inverse=None):
        batch, length, heads, dim = gate.shape
        rows, width = batch * length, heads * dim
        packed = inverse is not None
        bs, ts, hs = (0, *y.stride()[:2]) if packed else y.stride()[:3]
        _gate[(triton.cdiv(out.size(0), 4), triton.cdiv(width, 256))](
            y, gate, inverse if packed else gate, out.view(torch.uint8), length, rows, heads, dim,
            bs, ts, hs, packed, 4, 256, num_warps=4, enable_fp_fusion=False)
        return out

    def project(self, op, y, gate, inverse=None):
        batch, length, h, d = gate.shape
        rows = batch * length
        out = torch.empty((triton.cdiv(rows, 16)*16, h*d), device=gate.device, dtype=op.w.dtype)
        self.encode(y, gate, out, inverse)
        return op.project_encoded(out, rows, (batch, length), gate.dtype)

    def packed(self, layer, q, k, v, gate):
        if (layer.training or not layer.is_causal or layer.config._attn_implementation != "sdpa"
                or not self.supports(gate)):
            return None
        b, length, h, d = gate.shape
        if (q.shape != (b, h, length, d) or k.shape != (b, self.kv_heads, length, d)
                or v.shape != k.shape or any(x.dtype != gate.dtype or not x.is_contiguous() for x in (q,k,v))):
            return None
        mapping = layer._axon_output_layout()
        if mapping is None:
            return None
        (_, indices, offsets, longest), inverse = mapping
        real = len(indices)
        pq, pk, pv = (gate.new_empty((real, heads, d)) for heads in (h, self.kv_heads, self.kv_heads))
        _pack_heads[(triton.cdiv(real, 4), h + self.kv_heads)](
            q, k, v, indices, pq, pk, pv, length, real, h, self.kv_heads, d, 4, num_warps=4)
        y, *_ = torch.ops.aten._flash_attention_forward.default(
            pq, pk, pv, offsets, offsets, longest, longest, 0., True, False, scale=layer.scaling)
        return self.project(layer.o_proj, y, gate, inverse)


def bind(model, root, stage):
    device = next(model.parameters()).device
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise ValueError("attention output tactics require the measured SM120 target")
    layers = []
    for name, layer in model.named_modules():
        preparation = getattr(layer, "prefill_rotary", None)
        if preparation is None:
            continue
        output = PrefillOutput(stage)
        if ((preparation.dim, preparation.q_heads, preparation.kv_heads)
                != (output.dim, output.heads, output.kv_heads)
                or not hasattr(layer, "_axon_output_layout") or not hasattr(layer.o_proj, "project_encoded")
                or layer.o_proj.w.dtype != torch.float8_e4m3fn):
            raise ValueError(f"incompatible attention output operator at {name}")
        layer.prefill_output = output
        layers.append(name)
    if not layers:
        raise ValueError("no matching attention output layers")
    return dict(operator="prefill-attention-output", layers=layers, bounds=stage["bounds"])
