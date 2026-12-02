"""CUDA-graph-compatible single-token GDN convolution and gated RMS operations."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def conv_qkv(Packed, Weight, State, Q, K, V, Width: tl.constexpr, Taps: tl.constexpr,
             StateBatch: tl.constexpr, StateChannel: tl.constexpr, StateTap: tl.constexpr,
             Tile: tl.constexpr, Indirect: tl.constexpr = False, InputStride: tl.constexpr = 0, ValueWidth: tl.constexpr = 0):
    if Indirect:
        State = tl.load(State).to(tl.pointer_type(tl.bfloat16))
    column = tl.program_id(0) * Tile + tl.arange(0, Tile)
    part = tl.program_id(1)
    batch = tl.program_id(2)
    value_width = ValueWidth if ValueWidth else Width
    size = tl.where(part == 2, value_width, Width)
    channel = part * Width + column
    address = State + batch * StateBatch + channel * StateChannel
    acc = tl.full((Tile,), 0, tl.float32)
    for tap in tl.static_range(Taps):
        if tap + 1 == Taps:
            values = tl.load(Packed + batch * (InputStride if InputStride else 2 * Width + value_width) + channel, column < size, 0)
        else:
            values = tl.load(address + (tap + 1) * StateTap, column < size, 0)
        tl.store(address + tap * StateTap, values, column < size)
        weight = tl.load(Weight + channel * Taps + tap, column < size, 0)
        acc = tl.fma(values.to(tl.float32), weight.to(tl.float32), acc)
    bf = acc.to(tl.bfloat16).to(tl.float32)
    result = libdevice.div_rn(bf, 1.0 + libdevice.exp(-bf))
    dest = tl.where(part == 0, Q, tl.where(part == 1, K, V))
    tl.store(dest + batch * size + column, result, column < size)


@triton.jit
def gated_rms(Core, Z, Weight, Out, Width: tl.constexpr, Eps: tl.constexpr,
              Tile: tl.constexpr, Heads: tl.constexpr = 1, GateStride: tl.constexpr = 0):
    row = tl.program_id(0)
    col = tl.arange(0, Tile)
    address = row * Width + col
    x = tl.load(Core + address, col < Width, 0).to(tl.float32)
    gate_address = (row // Heads * GateStride + row % Heads * Width + col) if GateStride else address
    z = tl.load(Z + gate_address, col < Width, 0).to(tl.float32)
    weight = tl.load(Weight + col, col < Width, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / Width + Eps)
    activation = libdevice.div_rn(z, 1.0 + libdevice.exp(-z))
    tl.store(Out + address, x * inv * weight * activation, col < Width)


@triton.jit
def project_gates(X, A, B, Decay, Bias, Beta, G, Width: tl.constexpr, Heads: tl.constexpr,
                  Tile: tl.constexpr):
    head = tl.program_id(0)
    batch = tl.program_id(1)
    col = tl.arange(0, Tile)
    x = tl.load(X + batch * Width + col, col < Width, 0).to(tl.float32)
    offset = head * Width + col
    a = tl.load(A + offset, col < Width, 0).to(tl.float32)
    b = tl.load(B + offset, col < Width, 0).to(tl.float32)
    # Both linear projections return BF16 before the original nonlinearities.
    av = tl.sum(x * a, 0).to(tl.bfloat16).to(tl.float32) + tl.load(Bias + head)
    bv = tl.sum(x * b, 0).to(tl.bfloat16).to(tl.float32)
    softplus = tl.where(av > 20.0, av, libdevice.log1p(libdevice.exp(av)))
    tl.store(G + batch * Heads + head, tl.load(Decay + head) * softplus)
    tl.store(Beta + batch * Heads + head, libdevice.div_rn(1.0, 1.0 + libdevice.exp(-bv)))
