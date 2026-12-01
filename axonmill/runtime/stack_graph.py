"""Replay all hybrid decoder layers once against request-owned cache storage."""

import torch
import triton
import triton.language as tl
from transformers.cache_utils import DynamicLayer

from .gdn_block_graph import conv_layout
from .split_decode import _partial, _finish


@triton.jit
def _append(K, V, Slots, Length, H: tl.constexpr, D: tl.constexpr, Cap: tl.constexpr,
            BD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BD)
    index = (row * Cap + tl.load(Length) - 1) * D + col
    for plane in tl.static_range(2):
        dest = tl.load(Slots + plane).to(tl.pointer_type(tl.bfloat16))
        src = K if plane == 0 else V
        tl.store(dest + index, tl.load(src + row * D + col, col < D, 0), col < D)


@triton.jit
def _prepare_qkv(Packed, QGain, KGain, Cos, Sin, Q, Slots, Length,
                 H: tl.constexpr, KV: tl.constexpr, D: tl.constexpr, Rotary: tl.constexpr,
                 Cap: tl.constexpr, QEps: tl.constexpr, KEps: tl.constexpr, BD: tl.constexpr):
    head, batch = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, BD)
    base = Packed + batch * (2 * H + 2 * KV) * D
    valid = col < D
    if head < H:
        x = tl.load(base + head * (2 * D) + col, valid, 0).to(tl.float32)
        gain = tl.load(QGain + col, valid, 0)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + QEps)
    else:
        x = tl.load(base + (H + head) * D + col, valid, 0).to(tl.float32)
        gain = tl.load(KGain + col, valid, 0)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + KEps)
    norm = (x * inv * gain).to(tl.bfloat16).to(tl.float32)
    partner = tl.gather(norm, (col + Rotary // 2) % Rotary, 0)
    rotated = tl.where(col < Rotary // 2, -partner, partner)
    cos = tl.load(Cos + batch * Rotary + col, col < Rotary, 0).to(tl.float32)
    sin = tl.load(Sin + batch * Rotary + col, col < Rotary, 0).to(tl.float32)
    # Match both BF16 multiplies in the model before their BF16 sum.
    first = (norm * cos).to(tl.bfloat16).to(tl.float32)
    second = (rotated * sin).to(tl.bfloat16).to(tl.float32)
    result = tl.where(col < Rotary, first + second, norm)
    if head < H:
        tl.store(Q + (batch * H + head) * D + col, result, valid)
    else:
        k = tl.load(Slots).to(tl.pointer_type(tl.bfloat16))
        v = tl.load(Slots + 1).to(tl.pointer_type(tl.bfloat16))
        offset = ((batch * KV + head - H) * Cap + tl.load(Length) - 1) * D + col
        value = tl.load(base + (H + KV + head) * D + col, valid, 0)
        tl.store(k + offset, result, valid)
        tl.store(v + offset, value, valid)


@triton.jit
def _read(Q, Slots, Mask, Parts, Lse, Length, Scale: tl.constexpr, H: tl.constexpr,
          KV: tl.constexpr, D: tl.constexpr, Cap: tl.constexpr, Mode: tl.constexpr,
          BD: tl.constexpr, Skip: tl.constexpr):
    k = tl.load(Slots).to(tl.pointer_type(tl.bfloat16))
    v = tl.load(Slots + 1).to(tl.pointer_type(tl.bfloat16))
    live = tl.load(Length)
    if not Skip or tl.program_id(0) * 32 < live:
        _partial(Q, k, v, Mask, Parts, Lse, live, Scale, H, KV, D,
                 H * D, D, KV * Cap * D, Cap * D, D, KV * Cap * D, Cap * D, D,
                 Cap, 0, 1, Mode, 32, BD)


@triton.jit
def _reduce_live(Parts, Lse, Out, live, D: tl.constexpr, Storage: tl.constexpr,
                 BS: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    blocks, col = tl.arange(0, BS), tl.arange(0, BD)
    lse = tl.load(Lse + row * Storage + blocks, blocks < live, -float("inf"))
    high = tl.max(lse, 0)
    w = tl.exp(lse - tl.where(high == -float("inf"), 0.0, high))
    values = tl.load(Parts + (row * Storage + blocks[:, None]) * D + col[None, :],
                     (blocks[:, None] < live) & (col[None, :] < D), 0)
    den = tl.sum(w, 0)
    tl.store(Out + row * D + col, tl.sum(values * w[:, None], 0) /
             tl.where(den > 0, den, 1.0), col < D)


@triton.jit
def _finish_live(Parts, Lse, Out, Length, D: tl.constexpr, Storage: tl.constexpr,
                 BD: tl.constexpr):
    # Match the reference's reduction tree at every length. Capacity sets
    # only the row stride; no stale or uninitialized partial can contribute.
    live = tl.cdiv(tl.load(Length), 32)
    if live <= 1:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 1, BD)
    elif live <= 2:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 2, BD)
    elif live <= 4:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 4, BD)
    elif live <= 8:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 8, BD)
    elif live <= 16:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 16, BD)
    elif live <= 32:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 32, BD)
    elif live <= 64:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 64, BD)
    elif live <= 128:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 128, BD)
    else:
        _reduce_live(Parts, Lse, Out, live, D, Storage, 256, BD)


def attention_block(decoder, hidden, embeddings, mask, length, cap, mode, scratch, fuse_norms, live_tiles, fused_rope=False):
    attn = decoder.self_attn
    batch = hidden.size(0)
    dim = attn.head_dim
    kv = scratch.size(1)
    heads = kv * attn.num_key_value_groups
    shape = (batch, 1, -1, dim)
    q = hidden.new_empty(batch, heads, 1, dim)
    k = hidden.new_empty(batch, kv, 1, dim)
    v = torch.empty_like(k)
    result = torch.empty_like(hidden)
    mixed = hidden.new_empty(batch, 1, heads, dim)
    splits = cap // 32
    parts = torch.empty((batch, heads, splits, dim), device=hidden.device, dtype=torch.float32)
    lse = parts.new_empty(batch, heads, splits)
    slots = torch.tensor([scratch.data_ptr(), scratch.data_ptr()], device=hidden.device, dtype=torch.int64)
    rotate = type(attn).forward.__globals__["apply_rotary_pos_emb"]
    gains = {n: 1 + n.weight.float() for n in
             (attn.q_norm, attn.k_norm, decoder.input_layernorm, decoder.post_attention_layernorm)}

    if fuse_norms:
        from .norm import _rms
        norm_buffers = {n: [hidden.new_empty(batch, width, n.weight.numel()) for _ in range(2)]
                        for n, width in ((attn.q_norm, heads), (attn.k_norm, kv),
                                         (decoder.input_layernorm, 1), (decoder.post_attention_layernorm, 1))}

    def rms(x, norm):
        if fuse_norms:
            src, dst = norm_buffers[norm]
            src.view_as(x).copy_(x)
            width = src.size(-1)
            _rms[(src.numel() // width,)](src, gains[norm], dst, width, norm.eps,
                                         triton.next_power_of_2(width), enable_fp_fusion=False)
            return dst.view_as(x)
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + norm.eps) * gains[norm]).to(x.dtype)

    if fused_rope:
        rotary = embeddings[0].size(-1)
        if not (0 < rotary <= dim and rotary % 2 == 0 and embeddings[0].shape == (batch, 1, rotary)
                and all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in embeddings)):
            raise ValueError("fused Q/K preparation requires contiguous per-lane BF16 rotary tables")
        group_buffer = hidden.new_empty(batch, 1, (2 * heads + 2 * kv) * dim)
        query_gate = group_buffer[:, :, :2 * heads * dim].view(batch, 1, heads, 2 * dim)[..., dim:]

    def run():
        width = triton.next_power_of_2(dim)
        if fused_rope:
            attn.grouped_decode_inputs(rms(hidden, decoder.input_layernorm), output=group_buffer)
            _prepare_qkv[(heads + kv, batch)](
                group_buffer, gains[attn.q_norm], gains[attn.k_norm], *embeddings, q, slots, length,
                heads, kv, dim, rotary, cap, attn.q_norm.eps, attn.k_norm.eps, width,
                enable_fp_fusion=False)
            gate = query_gate
        else:
            projected, keys, values = attn.grouped_decode_inputs(rms(hidden, decoder.input_layernorm))
            query, gate = projected.reshape(batch, 1, -1, 2 * dim).chunk(2, -1)
            query, keys = rotate(rms(query, attn.q_norm).transpose(1, 2),
                                 rms(keys.view(shape), attn.k_norm).transpose(1, 2), *embeddings)
            q.copy_(query)
            k.copy_(keys)
            v.copy_(values.view(shape).transpose(1, 2))
            _append[(batch * kv,)](k, v, slots, length, kv, dim, cap, width)
        _read[(splits, heads, batch)](q, slots, mask, parts, lse, length, attn.scaling,
                                      heads, kv, dim, cap, mode, width, live_tiles)
        if live_tiles:
            _finish_live[(batch * heads,)](parts, lse, mixed, length, dim, splits, width)
        else:
            _finish[(batch * heads,)](parts, lse, mixed, splits, dim, triton.next_power_of_2(splits), width)
        residual = hidden + attn.o_proj(mixed.view(batch, 1, -1) * gate.reshape(batch, 1, -1).sigmoid())
        result.copy_(residual + decoder.mlp(rms(residual, decoder.post_attention_layernorm)))
    return run, result, slots


class Stack:
    def __init__(self, decoder, batches, fuse_norms, live_tiles, compact=False, fused_rope=False):
        self.fused_rope = fused_rope
        self.compact = compact
        self.live_tiles = live_tiles
        self.fuse_norms = fuse_norms
        self.decoder = decoder
        self.batches = batches
        self.graphs = {}
        self.linear = []
        self.full = []
        for i, layer in enumerate(decoder.layers):
            if layer.layer_type == "linear_attention" and hasattr(layer, "_axon_build_decode_block"):
                self.linear.append(i)
            elif layer.layer_type == "full_attention" and hasattr(layer.self_attn, "grouped_decode_inputs"):
                self.full.append(i)
            else:
                raise ValueError("decoder stack requires direct DeltaNet state and grouped attention projections")

    def capture(self, x, embeddings, cache, cap, mode):
        hidden = x.contiguous().clone()
        rope = [t.contiguous().clone() for t in embeddings]
        length = torch.ones(1, dtype=torch.int32, device=x.device)
        mask = torch.ones((x.size(0), cap), dtype=torch.bool, device=x.device)
        scratch = {}
        blocks, linear, full = [], [], []
        src = hidden
        for i, decoder in enumerate(self.decoder.layers):
            if i in self.linear:
                run, dest, out, memory, conv = decoder._axon_build_decode_block(
                    src if self.compact else x, cache.layers[i], deferred=True, fuse_norms=self.fuse_norms,
                    compact=self.compact,
                )
                blocks.append((src, None if self.compact else dest, run))
                linear.append((i, memory, conv))
            else:
                state = cache.layers[i]
                size = (x.size(0), state.keys.size(1), cap, state.keys.size(-1))
                if size not in scratch:
                    scratch[size] = x.new_zeros(size)
                run, out, slot = attention_block(decoder, src, rope, mask, length, cap, mode, scratch[size], self.fuse_norms, self.live_tiles, self.fused_rope)
                blocks.append((None, None, run))
                full.append((i, slot))
            src = out

        def replay_blocks():
            for source, dest, run in blocks:
                if dest is not None:
                    dest.copy_(source)
                run()
        replay_blocks()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay_blocks()
        print(f"Captured hybrid decoder stack B={x.size(0)} capacity={cap} mask={mode}", flush=True)
        return graph, hidden, rope, length, mask, linear, full, src, (blocks, scratch)

    def __call__(self, x, embeddings, mask, linear_mask, cache, use_cache, kwargs):
        if (x.size(1) != 1 or x.size(0) not in self.batches or not use_cache or cache is None
                or linear_mask is not None or self.decoder.training or torch.is_grad_enabled()
                or self.decoder.config._attn_implementation != "sdpa"
                or kwargs.get("output_attentions") or kwargs.get("output_hidden_states")
                or x.dtype != torch.bfloat16 or not cache.has_previous_state()):
            return None
        batch = x.size(0)
        length = cache.get_seq_length() + 1
        capacities = (2048, 4096, 8192) if self.live_tiles else (512, 2048, 4096, 8192)
        cap = next((c for c in capacities if c >= length), None)
        if cap is None or (mask is not None and (mask.dtype != torch.bool or mask.ndim != 4
                or mask.size(0) not in (1, batch) or mask.shape[1:] != (1, 1, length))):
            return None
        layouts = []
        for i in self.linear:
            state = cache.layers[i]
            layer = self.decoder.layers[i].linear_attn
            if state.conv_states is None or state.recurrent_states is None:
                return None
            rec = state.recurrent_states
            layout = conv_layout(state.conv_states, batch, layer.key_dim * 3, layer.conv_kernel_size)
            if (layout is None or rec.dtype not in (torch.bfloat16, torch.float32) or not rec.is_contiguous()
                    or rec.shape != (batch, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)):
                return None
            layouts.append((layout, rec.dtype))
        for i in self.full:
            state = cache.layers[i]
            if (type(state) is not DynamicLayer or not state.is_initialized or state.get_seq_length() != length - 1
                    or state.keys.dtype != x.dtype or state.values.shape != state.keys.shape):
                return None
        # HF omits a batch mask when all rows have equal lengths. Reuse the
        # padded-batch graph and reset its flags when the next batch is dense.
        masked_graph = mask is not None or (self.live_tiles and batch > 1)
        key = (batch, cap, masked_graph, tuple(layouts), tuple(t.shape for t in embeddings))
        if key not in self.graphs:
            self.graphs[key] = self.capture(x, embeddings, cache, cap, int(masked_graph))
        graph, hidden, rope, counter, flags, linear, full, result, _ = self.graphs[key]
        hidden.copy_(x)
        for dst, source in zip(rope, embeddings):
            dst.copy_(source)
        counter.fill_(length)
        if mask is not None:
            flags[:, :length].copy_(mask[:, 0, 0])
        elif masked_graph:
            flags[:, :length].fill_(True)
        for i, memory, conv in linear:
            state = cache.layers[i]
            memory.select(state.recurrent_states)
            conv.select(state.conv_states)
        stream = torch.cuda.current_stream(x.device)
        for i, slot in full:
            state = cache.layers[i]
            lease = getattr(state, "_axon_stack_kv", None)
            if (lease is None or lease[0] is not state.keys or lease[1] is not state.values
                    or lease[2].size(2) != cap):
                banks = []
                for old in (state.keys, state.values):
                    b, h, _, d = old.shape
                    new = old.new_empty(b, h, cap, d)
                    new[:, :, :length - 1].copy_(old)
                    banks.append(new)
                keys, values = banks
            else:
                keys, values = lease[2:]
            for j, bank in enumerate((keys, values)):
                addr = bank.data_ptr()
                attr = ("_axon_k", "_axon_v")[j]
                if getattr(slot, attr, None) != addr:
                    slot[j].fill_(addr)
                    setattr(slot, attr, addr)
                bank.record_stream(stream)
            state.keys, state.values = keys[:, :, :length], values[:, :, :length]
            state._axon_stack_kv = (state.keys, state.values, keys, values)
        graph.replay()
        return result.clone()


def bind(model, root, stage):
    decoder, = [m for m in model.modules() if type(m).__name__ == stage["decoder"]]
    decoder._axon_stack = Stack(decoder, stage["batches"], stage.get("fuse_norms", False), stage.get("live_tiles", False), stage.get("compact", False), stage.get("fused_rope", False))
    return dict(operator="whole-stack-decode", layers=len(decoder.layers))
