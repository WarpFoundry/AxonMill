"""CUDA kernels for short GDN verification blocks and compact accepted-prefix commits."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _convolve(Raw, History, Weight, Bias, Packed, T: tl.constexpr, C: tl.constexpr,
              N: tl.constexpr, HB: tl.constexpr, HC: tl.constexpr, HT: tl.constexpr,
              HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = tl.program_id(1)
    b = tl.program_id(2)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(N):
        pos = t + tap + 1 - N
        if pos < 0:
            x = tl.load(History + b * HB + c * HC + (N + pos) * HT, c < C, 0)
        else:
            x = tl.load(Raw + (b * T + pos) * C + c, c < C, 0)
        w = tl.load(Weight + c * N + tap, c < C, 0)
        acc = tl.fma(x.to(tl.float32), w.to(tl.float32), acc)
    if HAS_BIAS:
        acc += tl.load(Bias + c, c < C, 0).to(tl.float32)
    # Depthwise conv returns the projection dtype before SiLU.
    mixed = acc.to(Raw.dtype.element_ty).to(tl.float32)
    tl.store(Packed + (b * T + t) * C + c,
             libdevice.div_rn(mixed, 1.0 + libdevice.exp(-mixed)), c < C)


@triton.jit
def _verify_updates(Packed, A, Bproj, ALog, Bias, Initial, Key, Delta, Decay, Output,
                    T: tl.constexpr, KH: tl.constexpr, VH: tl.constexpr,
                    K: tl.constexpr, V: tl.constexpr, TILE: tl.constexpr):
    batch = tl.program_id(0)
    h = tl.program_id(1)
    group = h // (VH // KH)
    tile = tl.program_id(2)
    k = tl.arange(0, K)
    v = tile * TILE + tl.arange(0, TILE)
    state_ix = ((batch * VH + h) * K + k[:, None]) * V + v[None, :]
    state = tl.load(Initial + state_ix).to(tl.float32)
    log_a = tl.load(ALog + h).to(tl.float32)
    bias = tl.load(Bias + h).to(tl.float32)
    for t in range(T):
        token = batch * T + t
        head = token * VH + h
        row = Packed + token * (2 * KH * K + VH * V)
        q = tl.load(row + group * K + k).to(tl.float32)
        key = tl.load(row + (group + KH) * K + k).to(tl.float32)
        value = tl.load(row + 2 * KH * K + h * V + v).to(tl.float32)
        q *= tl.rsqrt(tl.sum(q * q, 0) + 1e-6) * (K ** -0.5)
        key *= tl.rsqrt(tl.sum(key * key, 0) + 1e-6)
        av = tl.load(A + head).to(tl.float32) + bias
        log_decay = -libdevice.exp(log_a) * tl.where(
            av > 20.0, av, libdevice.log1p(libdevice.exp(av)))
        decay = tl.exp(log_decay)
        bv = tl.load(Bproj + head).to(tl.float32)
        beta = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-bv)).to(Bproj.dtype.element_ty).to(tl.float32)
        state *= decay
        delta = (value - tl.sum(key[:, None] * state, 0)) * beta
        state += key[:, None] * delta[None, :]
        tl.store(Output + head * V + v, tl.sum(q[:, None] * state, 0))
        tl.store(Delta + head * V + v, delta)
        if tile == 0:
            tl.store(Key + head * K + k, key)
            tl.store(Decay + head, decay)


@triton.jit(do_not_specialize=["accepted"])
def _commit(Initial, Key, Delta, Decay, Raw, History, OtherState, OtherHistory, accepted,
            T: tl.constexpr, VH: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
            C: tl.constexpr, N: tl.constexpr, HB: tl.constexpr, HC: tl.constexpr,
            HT: tl.constexpr, MIRROR: tl.constexpr, MB: tl.constexpr, MH: tl.constexpr,
            MK: tl.constexpr, MV: tl.constexpr, CB: tl.constexpr, CC: tl.constexpr, CT: tl.constexpr,
            TILE: tl.constexpr, BLOCK: tl.constexpr):
    # Recurrent positions and conv channels use disjoint CTAs in one launch.
    batch = tl.program_id(1)
    block = tl.program_id(0)
    if block < VH * (V // TILE):
        h = block // (V // TILE)
        k = tl.arange(0, K)
        v = block % (V // TILE) * TILE + tl.arange(0, TILE)
        ix = ((batch * VH + h) * K + k[:, None]) * V + v[None, :]
        state = tl.load(Initial + ix).to(tl.float32)
        for t in range(accepted):
            head = (batch * T + t) * VH + h
            key = tl.load(Key + head * K + k)
            delta = tl.load(Delta + head * V + v)
            state = state * tl.load(Decay + head)
            state += key[:, None] * delta[None, :]
        tl.store(Initial + ix, state)
        if MIRROR:
            dst = batch * MB + h * MH + k[:, None] * MK + v[None, :] * MV
            tl.store(OtherState + dst, state)
    else:
        c = (block - VH * (V // TILE)) * BLOCK + tl.arange(0, BLOCK)
        hist = History + batch * HB + c * HC
        # Ascending taps read from a later tap or the candidate input. Each
        # channel has exactly one writer; no other CTA consumes the old taps.
        for tap in tl.static_range(N):
            pos = accepted + tap - N
            if pos < 0:
                x = tl.load(hist + (N + pos) * HT, c < C, 0)
            else:
                x = tl.load(Raw + (batch * T + pos) * C + c, c < C, 0)
            tl.store(hist + tap * HT, x, c < C)
            if MIRROR:
                tl.store(OtherHistory + batch * CB + c * CC + tap * CT, x, c < C)


def ledger(initial, width, storage=None):
    """Reuse the accepted-prefix journal at stable addresses across rounds."""
    batch, heads, k, v = initial.shape
    n = batch * width * heads
    if not isinstance(storage, tuple) or storage[2].numel() < n:
        storage = tuple(initial.new_empty(size, dtype=torch.float32) for size in (n * k, n * v, n))
    return storage


def verify(raw, history, weight, bias, a, b, a_log, dt_bias, initial, key_heads, storage=None, buffers=None):
    """Return verified outputs and the state needed to commit one common prefix."""
    batch, width, channels = raw.shape
    _, value_heads, k, v = initial.shape
    taps = history.shape[-1]
    if not (raw.is_contiguous() and initial.is_contiguous() and weight.is_contiguous()
            and a.is_contiguous() and b.is_contiguous() and v % 16 == 0
            and triton.next_power_of_2(k) == k and value_heads % key_heads == 0
            and channels == 2 * key_heads * k + value_heads * v
            and weight.shape == (channels, 1, taps)):
        raise ValueError("unsupported GDN verification tensor layout")
    if buffers is None:
        packed = torch.empty_like(raw)
        output = raw.new_empty((batch, width, value_heads, v))
    else:
        if "packed" not in buffers:
            buffers["packed"] = torch.empty_like(raw)
            buffers["output"] = raw.new_empty((batch, width, value_heads, v))
        packed, output = buffers["packed"], buffers["output"]
    _convolve[(triton.cdiv(channels, 128), width, batch)](
        raw, history, weight, bias, packed, width, channels, taps, *history.stride(),
        bias is not None, 128)
    keys, deltas, decays = ledger(initial, width) if storage is None else storage
    _verify_updates[(batch, value_heads, v // 16)](
        packed, a, b, a_log, dt_bias, initial, keys, deltas, decays, output,
        width, key_heads, value_heads, k, v, 16)
    return output, (initial, keys, deltas, decays, raw, history)


def commit(transaction, accepted, mirror=None):
    """Commit accepted block inputs to the original target cache in place."""
    initial, keys, deltas, decays, raw, history = transaction
    batch, width, channels = raw.shape
    if not 0 <= accepted <= width:
        raise ValueError("accepted inputs exceed the verification block")
    if accepted:
        _, heads, k, v = initial.shape
        other_state, other_conv = (initial, history) if mirror is None else mirror
        _commit[(heads * (v // 16) + triton.cdiv(channels, 128), batch)](
            initial, keys, deltas, decays, raw, history, other_state, other_conv,
            accepted, width, heads, k, v, channels, history.shape[-1], *history.stride(),
            mirror is not None, *other_state.stride(), *other_conv.stride(), 16, 128)
