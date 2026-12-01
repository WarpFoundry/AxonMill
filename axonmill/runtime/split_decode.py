"""Split a single-query grouped attention reduction across contiguous token ranges."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, Mask, Parts, Lse, length, scale, H: tl.constexpr, KV: tl.constexpr,
             D: tl.constexpr, SQB: tl.constexpr, SQH: tl.constexpr, skb, skh, skt, svb, svh, svt,
             smb, smh, smt, mode: tl.constexpr, T: tl.constexpr, BD: tl.constexpr):
    block, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lane = tl.arange(0, BD)
    token = block * T + tl.arange(0, T)
    valid = token < length
    q = tl.load(Q + batch * SQB + head * SQH + lane, lane < D, 0).to(tl.float32)
    kh = head // (H // KV)
    k = tl.load(K + batch * skb + kh * skh + token[:, None] * skt + lane[None, :],
                valid[:, None] & (lane[None, :] < D), 0).to(tl.float32)
    score = tl.sum(k * q[None, :], 1) * scale
    if mode != 0:
        mask = tl.load(Mask + batch * smb + head * smh + token * smt, valid, 0)
        if mode == 1:
            valid = valid & mask
        else:
            score += mask.to(tl.float32)
    score = tl.where(valid, score, -float("inf"))
    high = tl.max(score, 0)
    safe = tl.where(high == -float("inf"), 0.0, high)
    weight = tl.exp(score - safe)
    total = tl.sum(weight, 0)
    value = tl.load(V + batch * svb + kh * svh + token[:, None] * svt + lane[None, :],
                    valid[:, None] & (lane[None, :] < D), 0).to(tl.float32)
    acc = tl.sum(weight[:, None] * value, 0) / tl.where(total == 0, 1.0, total)
    row = (batch * H + head) * tl.num_programs(0) + block
    tl.store(Parts + row * D + lane, acc, lane < D)
    tl.store(Lse + row, safe + tl.log(total))


@triton.jit
def _finish(Parts, Lse, Out, splits, D: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    block, lane = tl.arange(0, BS), tl.arange(0, BD)
    lse = tl.load(Lse + row * splits + block, block < splits, -float("inf"))
    high = tl.max(lse, 0)
    weights = tl.exp(lse - tl.where(high == -float("inf"), 0.0, high))
    partials = tl.load(Parts + (row * splits + block[:, None]) * D + lane[None, :],
                       (block[:, None] < splits) & (lane[None, :] < D), 0)
    den = tl.sum(weights, 0)
    tl.store(Out + row * D + lane, tl.sum(partials * weights[:, None], 0) /
             tl.where(den > 0, den, 1.0), lane < D)


def attend_one(q, k, v, mask, scale):
    batch, heads, _, dim = q.shape
    length, kv = k.size(2), k.size(1)
    if (length == 0 or length > 8192 or dim > 256 or dim != v.size(-1)
            or heads % kv or any(t.stride(-1) != 1 for t in (q, k, v))):
        return None
    mode = 0
    strides = (0, 0, 0)
    if mask is not None:
        if (mask.ndim != 4 or mask.size(0) not in (1, batch) or mask.size(1) not in (1, heads)
                or mask.size(2) != 1 or mask.size(3) != length
                or not (mask.dtype == torch.bool or mask.is_floating_point())):
            return None
        mode = 1 if mask.dtype == torch.bool else 2
        strides = (mask.stride(0) if mask.size(0) > 1 else 0,
                   mask.stride(1) if mask.size(1) > 1 else 0, mask.stride(3))
    splits = triton.cdiv(length, 32)
    parts = torch.empty((batch, heads, splits, dim), device=q.device, dtype=torch.float32)
    lse = parts.new_empty((batch, heads, splits))
    out = q.new_empty((batch, 1, heads, dim))
    _partial[(splits, heads, batch)](q, k, v, q if mask is None else mask, parts, lse, length,
                                      scale, heads, kv, dim, *q.stride()[:2], *k.stride()[:3],
                                      *v.stride()[:3], *strides, mode, 32, triton.next_power_of_2(dim))
    _finish[(batch * heads,)](parts, lse, out, splits, dim, triton.next_power_of_2(splits),
                              triton.next_power_of_2(dim))
    return out
