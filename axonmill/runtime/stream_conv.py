"""Reuse causal convolution taps across neighboring prefill tokens on SM120."""

import torch
import triton
import triton.language as tl

from .gdn_conv_norm import tile_for


@triton.jit(do_not_specialize=["T"])
def _windows(X, W, Out, T, Width: tl.constexpr, Pitch: tl.constexpr, Batch: tl.constexpr,
             Streams: tl.constexpr, Channels: tl.constexpr, Steps: tl.constexpr,
             ChannelFirst: tl.constexpr):
    if ChannelFirst:
        tile, block = tl.program_id(1), tl.program_id(0)
    else:
        tile, block = tl.program_id(0), tl.program_id(1)
    t = (tile * Streams + tl.arange(0, Streams)) * Steps
    c = block * Channels + tl.arange(0, Channels)
    plane = tl.program_id(2) // Batch
    seq = tl.program_id(2) % Batch
    off = (seq * T + t[:, None]) * Pitch + plane * Width + c[None, :]
    valid = c[None, :] < Width
    m3 = tl.load(X + off - 3 * Pitch, (t[:, None] >= 3) & (t[:, None] < T + 3) & valid, 0).to(tl.float32)
    m2 = tl.load(X + off - 2 * Pitch, (t[:, None] >= 2) & (t[:, None] < T + 2) & valid, 0).to(tl.float32)
    m1 = tl.load(X + off - Pitch, (t[:, None] >= 1) & (t[:, None] < T + 1) & valid, 0).to(tl.float32)
    wc = (plane * Width + c) * 4
    w0 = tl.load(W + wc, c < Width, 0).to(tl.float32)
    w1 = tl.load(W + wc + 1, c < Width, 0).to(tl.float32)
    w2 = tl.load(W + wc + 2, c < Width, 0).to(tl.float32)
    w3 = tl.load(W + wc + 3, c < Width, 0).to(tl.float32)
    for i in tl.static_range(Steps):
        current = tl.load(X + off + i * Pitch, (t[:, None]+i < T) & valid, 0).to(tl.float32)
        val = tl.fma(m3, w0[None, :], tl.full((Streams, Channels), 0, tl.float32))
        val = tl.fma(m2, w1[None, :], val)
        val = tl.fma(m1, w2[None, :], val)
        val = tl.fma(current, w3[None, :], val).to(tl.bfloat16).to(tl.float32)
        val = (val * tl.sigmoid(val)).to(tl.bfloat16).to(tl.float32)
        if plane < 2:
            heads = val.reshape(Streams, Channels // 128, 128)
            scale = tl.rsqrt(tl.sum(heads * heads, 2) + 1.e-6)
            val = (heads * scale[:, :, None]).reshape(Streams, Channels)
        addr = ((plane * Batch + seq) * T + t[:, None] + i) * Width + c[None, :]
        tl.store(Out + addr, val, (t[:, None]+i < T) & valid)
        m3, m2, m1 = m2, m1, current


def launch(x, weight, out, schedule):
    batch, length, width3 = x.shape
    width = width3 // 3
    streams, channels, steps, warps, flip = schedule
    time, cols = triton.cdiv(length, streams * steps), triton.cdiv(width, channels)
    grid = (cols, time, batch * 3) if flip else (time, cols, batch * 3)
    _windows[grid](x, weight, out, length, width, x.stride(1), batch,
                   streams, channels, steps, flip, num_warps=warps)


def bind(model, root, stage):
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("register convolution schedules were measured on SM120")
    routes = []
    for route in stage["routes"]:
        batch, low, high = route["batch"], route["min_length"], route["max_length"]
        # Partition legacy ranges at the reference kernel's dispatch boundaries.
        # Q/K normalization needs the same thread reduction layout as that kernel.
        cuts = sorted({low, high + 1, *(v for v in (385, triton.cdiv(3072, batch)) if low < v <= high)})
        for start, end in zip(cuts, cuts[1:]):
            streams, channels, warps = tile_for(batch, start)
            _, _, steps, _, flip = route["tile"]
            routes.append((batch, start, end-1, (streams, channels, steps, warps, flip)))
    warmed = set()
    bound = 0
    for layer in model.modules():
        previous = getattr(layer, "normalized_qkv_prefill", None)
        if previous is None:
            continue
        w = layer.conv1d.weight
        width = w.size(0) // 3
        if w.size(-1) != 4 or layer.head_k_dim != 128 or width % 128 or w.dtype != torch.bfloat16:
            continue
        gap = layer.in_proj_z.out_features if hasattr(layer, "svd_input_pair") else 0
        # The wrapper also accepts contiguous copies from the generic model path.
        for batch, _, _, schedule in routes:
            for pitch in {3 * width + gap, 3 * width}:
                key = (batch, width, pitch, tuple(schedule))
                if key not in warmed:
                    sample = w.new_zeros((batch, 2, pitch))[..., :3*width]
                    launch(sample, w, w.new_empty((3, batch, 2, width)), schedule)
                    warmed.add(key)

        def convolve(x, weights, out=None, previous=previous):
            mixed = x.transpose(1, 2)
            batch, length, width3 = mixed.shape
            if (mixed.stride(2) == 1 and
                    (batch == 1 or mixed.stride(0) == length * mixed.stride(1))):
                for count, low, high, schedule in routes:
                    if count == batch and low <= length <= high:
                        if out is None:
                            out = mixed.new_empty((3, batch, length, width3 // 3))
                        launch(mixed, weights, out, schedule)
                        return out.unbind(0)
            return previous(x, weights, out)
        layer.normalized_qkv_prefill = convolve
        bound += 1
    if not bound:
        raise ValueError("the model has no matching normalized four-tap prefill convolution")
    return dict(operator="register-window-convolution", bound_layers=bound, prepared_variants=len(warmed))
