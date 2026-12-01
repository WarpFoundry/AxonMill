"""Write causal SiLU convolution and head-normalized Q/K directly to the recurrence layout."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T"])
def _conv_norm(X, W, Out, T, C: tl.constexpr, B: tl.constexpr,
               K: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, Gap: tl.constexpr = 0):
    time = tl.program_id(0) * BT + tl.arange(0, BT)
    channels = tl.program_id(1) * BC + tl.arange(0, BC)
    plane = tl.program_id(2) // B
    seq = tl.program_id(2) % B
    channel = plane * C + channels
    total = tl.full((BT, BC), 0, tl.float32)
    for tap in tl.static_range(K):
        pos = time + tap - K + 1
        val = tl.load(X + ((seq * T + pos[:, None]) * (3 * C + Gap) + channel[None, :]),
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


def tile_for(batch, length):
    if batch * length >= 3072:
        return 8, 512, 8
    if batch == 1 and length <= 384:
        return 16, 256, 8
    return 16, 128, 4


def launch(mixed, weights, out, tile):
    batch, length, channels = mixed.shape
    width = channels // 3
    bt, bc, warps = tile
    _conv_norm[(triton.cdiv(length, bt), triton.cdiv(width, bc), batch * 3)](
        mixed, weights, out, length, width, batch, weights.size(-1), 128, bt, bc, Gap=mixed.stride(1) - channels, num_warps=warps)


def prepare_convolution(weights, max_batch, context, row_gap=0):
    # Length is a runtime argument. Two tokens suffice to compile and load
    # the very same specialization used by a long request.
    width = weights.size(0) // 3
    variants = 0
    for batch in range(1, max_batch + 1):
        lengths = {64, 385, triton.cdiv(3072, batch)}
        tiles = {tile_for(batch, n) for n in lengths if 64 <= n <= context}
        if not tiles:
            continue
        sample = weights.new_zeros((batch, 2, 3 * width + row_gap))[:, :, :3 * width]
        out = weights.new_empty((3, batch, 2, width))
        for tile in sorted(tiles):
            launch(sample, weights, out, tile)
        variants += len(tiles)
    return variants


def normalized_convolve(x, weights, out=None):
    batch, channels, length = x.shape
    # The projection produces time-major contiguous rows. A strided caller
    # can use the same kernel with its logically identical row layout.
    mixed = x.transpose(1, 2)
    if mixed.stride(2) != 1 or (batch > 1 and mixed.stride(0) != length * mixed.stride(1)):
        mixed = mixed.contiguous()
    if out is None:
        out = torch.empty((3, batch, length, channels // 3), device=x.device, dtype=x.dtype)
    launch(mixed, weights, out, tile_for(batch, length))
    return out.unbind(0)
