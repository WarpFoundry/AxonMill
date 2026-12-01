"""Write causal SiLU convolution and head-normalized Q/K directly to the recurrence layout."""

import torch
import triton
import triton.language as tl


@triton.jit
def _conv_norm(X, W, Out, T, C: tl.constexpr, B: tl.constexpr,
               K: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    time = tl.program_id(0) * BT + tl.arange(0, BT)
    channels = tl.program_id(1) * BC + tl.arange(0, BC)
    plane = tl.program_id(2) // B
    seq = tl.program_id(2) % B
    channel = plane * C + channels
    total = tl.full((BT, BC), 0, tl.float32)
    for tap in tl.static_range(K):
        pos = time + tap - K + 1
        val = tl.load(X + ((seq * T + pos[:, None]) * 3 * C + channel[None, :]),
                      (pos[:, None] >= 0) & (pos[:, None] < T) & (channels[None, :] < C), 0)
        w = tl.load(W + channel * K + tap, channels < C, 0).to(tl.float32)
        total = tl.fma(val.to(tl.float32), w[None, :], total)
    z = total.to(tl.bfloat16).to(tl.float32)
    z = (z * tl.sigmoid(z)).to(tl.bfloat16).to(tl.float32)
    if plane < 2:
        heads = z.reshape(BT, BC // D, D)
        inverse = tl.rsqrt(tl.sum(heads * heads, 2) + 1e-6)
        z = (heads * inverse[:, :, None]).reshape(BT, BC)
    tl.store(Out + (((plane * B + seq) * T + time[:, None]) * C + channels[None, :]), z,
             (time[:, None] < T) & (channels[None, :] < C))


def normalized_convolve(x, weights, out=None):
    batch, channels, length = x.shape
    width = channels // 3
    # The projection produces time-major contiguous rows. A strided caller
    # can use the same kernel with its logically identical row layout.
    mixed = x.transpose(1, 2).contiguous()
    if out is None:
        out = torch.empty((3, batch, length, width), device=x.device, dtype=x.dtype)
    bt, bc, warps = 16, 128, 4
    if batch * length >= 3072:
        bt, bc, warps = 8, 512, 8
    elif batch == 1 and length <= 384:
        bt, bc, warps = 16, 256, 8
    _conv_norm[(triton.cdiv(length, bt), triton.cdiv(width, bc), batch * 3)](
        mixed, weights, out, length, width, batch, weights.size(-1), 128, bt, bc, num_warps=warps)
    return out.unbind(0)
