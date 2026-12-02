"""Fused head normalization, partial rotary embedding and persistent KV export."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "RopeStride"])
def _prepare(Pair, K, V, QGain, KGain, Cos, Sin, Q, Keys, Values,
             T, H: tl.constexpr, KV: tl.constexpr, D: tl.constexpr,
             Rotary: tl.constexpr, RopeStride, QEps: tl.constexpr,
             KEps: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    b = tl.program_id(2)
    d = tl.arange(0, D)
    row = b * T + t
    if h < H:
        pos = (row * H + h) * (2 * D)
        x = tl.load(Pair + pos[:, None] + d[None, :], t[:, None] < T, 0).to(tl.float32)
        gain = tl.load(QGain + d)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + QEps)
    else:
        pos = (row * KV + h - H) * D
        x = tl.load(K + pos[:, None] + d[None, :], t[:, None] < T, 0).to(tl.float32)
        gain = tl.load(KGain + d)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + KEps)
    norm = (x * inv[:, None] * gain[None, :]).to(tl.bfloat16).to(tl.float32)
    swap = tl.broadcast_to(((d + Rotary // 2) % Rotary)[None, :], (BT, D))
    partner = tl.gather(norm, swap, 1)
    addr = b * RopeStride + t[:, None] * Rotary + d[None, :]
    valid = (t[:, None] < T) & (d[None, :] < Rotary)
    cos = tl.load(Cos + addr, valid, 0).to(tl.float32)
    sin = tl.load(Sin + addr, valid, 0).to(tl.float32)
    first = (norm * cos).to(tl.bfloat16).to(tl.float32)
    second = (tl.where(d[None, :] < Rotary // 2, -partner, partner) * sin).to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(d[None, :] < Rotary, first + second, norm)
    if h < H:
        dst = ((b * H + h) * T + t[:, None]) * D + d[None, :]
        tl.store(Q + dst, rotated, t[:, None] < T)
    else:
        dst = ((b * KV + h - H) * T + t[:, None]) * D + d[None, :]
        v = tl.load(V + pos[:, None] + d[None, :], t[:, None] < T, 0)
        tl.store(Keys + dst, rotated, t[:, None] < T)
        tl.store(Values + dst, v, t[:, None] < T)


class RotaryPreparation:
    def __init__(self, layer, stage):
        self.dim = layer.head_dim
        self.q_heads = layer.q_proj.out_features // (2 * self.dim)
        self.kv_heads = layer.k_proj.out_features // self.dim
        self.rotary = stage["rotary"]
        self.q_gain = 1 + layer.q_norm.weight.detach().float()
        self.k_gain = 1 + layer.k_norm.weight.detach().float()
        self.eps = (layer.q_norm.eps, layer.k_norm.eps)
        self.limits = {batch: (lo, hi) for batch, lo, hi in stage["bounds"]}

    def supports(self, batch, length, rope):
        bounds = self.limits.get(batch)
        if bounds is None or not bounds[0] <= length <= bounds[1]:
            return False
        cos, sin = rope
        return (cos.dtype == sin.dtype == torch.bfloat16 and cos.shape == sin.shape
                and cos.ndim == 3 and cos.size(0) in (1, batch)
                and cos.shape[1:] == (length, self.rotary)
                and cos.stride() == sin.stride() and cos.stride()[1:] == (self.rotary, 1))

    def launch(self, pair, key, value, rope, query_out, key_out, value_out):
        batch, length = pair.shape[:2]
        cos, sin = rope
        _prepare[(length, self.q_heads + self.kv_heads, batch)](
            pair, key, value, self.q_gain, self.k_gain, cos, sin, query_out, key_out, value_out,
            length, self.q_heads, self.kv_heads, self.dim, self.rotary,
            cos.stride(0) if cos.size(0) > 1 else 0, *self.eps, 1, num_warps=4, enable_fp_fusion=False,
        )
        return query_out, key_out, value_out

    def eager(self, pair, key, value, rope):
        batch, length = pair.shape[:2]
        q = pair.new_empty((batch, self.q_heads, length, self.dim))
        k = key.new_empty((batch, self.kv_heads, length, self.dim))
        return self.launch(pair, key, value, rope, q, k, torch.empty_like(k))

    def graph(self, owner, layer, codes, rope, index):
        pair = owner.project(layer.q_proj, codes, "attn_pair")
        key = owner.project(layer.k_proj, codes, "key")
        value = owner.project(layer.v_proj, codes, "value")
        query_out = owner.buffer("rotated_queries", (owner.batch, self.q_heads, owner.cap, self.dim))
        shape = (owner.batch, self.kv_heads, owner.cap, self.dim)
        key_out = owner.state_buffer("key", index, shape)
        value_out = owner.state_buffer("value", index, shape)
        self.launch(pair, key, value, rope, query_out, key_out, value_out)
        owner.saved[index] = ("full", key_out, value_out)
        gate = pair.view(owner.batch, owner.cap, self.q_heads, 2 * self.dim)[..., self.dim:]
        return query_out, key_out, value_out, gate


def bind(model, root, stage):
    device = next(model.parameters()).device
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise ValueError("the fused rotary schedule requires SM120")
    matched = []
    for name, layer in model.named_modules():
        if not hasattr(layer, "q_norm") or not hasattr(layer, "grouped_decode_inputs"):
            continue
        d, h, kv = stage["dim"], stage["q_heads"], stage["kv_heads"]
        if (layer.head_dim != d or layer.q_proj.out_features != 2*h*d or
                layer.k_proj.out_features != kv*d or layer.v_proj.out_features != kv*d):
            raise ValueError(f"incompatible fused rotary geometry at {name}")
        layer.prefill_rotary = RotaryPreparation(layer, stage)
        matched.append(name)
    if not matched:
        raise ValueError("missing measured full-attention layers")
    return dict(operator="prefill-rotary-kv", layers=matched, bounds=stage["bounds"])
