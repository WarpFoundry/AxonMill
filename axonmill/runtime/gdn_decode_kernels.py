"""CUDA-graph-compatible single-token GDN convolution and gated RMS operations."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def conv_qkv(Packed, Weight, State, Q, K, V, Width: tl.constexpr, Taps: tl.constexpr,
             StateBatch: tl.constexpr, StateChannel: tl.constexpr, StateTap: tl.constexpr,
             Tile: tl.constexpr, Indirect: tl.constexpr = False):
    if Indirect:
        State = tl.load(State).to(tl.pointer_type(tl.bfloat16))
    column = tl.program_id(0) * Tile + tl.arange(0, Tile)
    part = tl.program_id(1)
    batch = tl.program_id(2)
    channel = part * Width + column
    address = State + batch * StateBatch + channel * StateChannel
    acc = tl.full((Tile,), 0, tl.float32)
    for tap in tl.static_range(Taps):
        if tap + 1 == Taps:
            values = tl.load(Packed + batch * (3 * Width) + channel, column < Width, 0)
        else:
            values = tl.load(address + (tap + 1) * StateTap, column < Width, 0)
        tl.store(address + tap * StateTap, values, column < Width)
        weight = tl.load(Weight + channel * Taps + tap, column < Width, 0)
        acc = tl.fma(values.to(tl.float32), weight.to(tl.float32), acc)
    bf = acc.to(tl.bfloat16).to(tl.float32)
    result = libdevice.div_rn(bf, 1.0 + libdevice.exp(-bf))
    dest = tl.where(part == 0, Q, tl.where(part == 1, K, V))
    tl.store(dest + batch * Width + column, result, column < Width)


@triton.jit
def gated_rms(Core, Z, Weight, Out, Width: tl.constexpr, Eps: tl.constexpr,
              Tile: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, Tile)
    address = row * Width + col
    x = tl.load(Core + address, col < Width, 0).to(tl.float32)
    z = tl.load(Z + address, col < Width, 0).to(tl.float32)
    weight = tl.load(Weight + col, col < Width, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / Width + Eps)
    activation = libdevice.div_rn(z, 1.0 + libdevice.exp(-z))
    tl.store(Out + address, x * inv * weight * activation, col < Width)
