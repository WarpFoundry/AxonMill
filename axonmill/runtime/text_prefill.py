"""Capture fresh singleton text prefill with a device length and request-owned caches."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from .fp8 import _encode, _swiglu_encode
from .gdn_conv_layout import _prefill
from .gdn_prefill_precision import _gated_encode
from .norm import _rms
from flashinfer.gdn_prefill import chunk_gated_delta_rule
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer


@triton.jit
def _prefix_norm_encode(X, Delta, Gain, H, Codes, Width: tl.constexpr, Eps: tl.constexpr,
                        Add: tl.constexpr, KeepBF16: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, Block)
    offset = row * Width + col
    valid = col < Width
    value = tl.load(X + offset, valid, 0).to(tl.float32)
    if Add:
        delta = tl.load(Delta + offset, valid, 0).to(tl.float32)
        summed = (value + delta).to(tl.bfloat16)
        tl.store(X + offset, summed, valid)
        value = summed.to(tl.float32)
    gain = tl.load(Gain + col, valid, 0)
    inv = tl.rsqrt(tl.sum(value * value, 0) / Width + Eps)
    h = (value * inv * gain).to(tl.bfloat16)
    if KeepBF16:
        tl.store(H + offset, h, valid)
    codes = tl.clamp(h.to(tl.float32) * 4., -448., 448.).to(tl.float8e4nv)
    tl.store(Codes + offset, codes.to(tl.uint8, bitcast=True), valid)


class PrefixGraph:
    def __init__(self, model, tables, cap, grouped, batch=1, fuse_norm=False):
        body = model.model.language_model
        self.config = body.config
        self.cap, self.batch = cap, batch
        self.device = body.embed_tokens.weight.device
        self.buffers = {}
        self.gains = {}
        self.recurrence_plan = None
        if batch == 1:
            factory = getattr(body, "_axon_recurrence_plans", {}).get(cap)
            if factory is not None:
                self.recurrence_plan = factory()
        self.ids = torch.zeros((batch, cap), device=self.device, dtype=torch.long)
        self.offsets = torch.tensor([0, cap], device=self.device, dtype=torch.int32)
        self.mask = torch.ones_like(self.ids, dtype=torch.bool) if batch > 1 else None
        self.fixed_offsets = torch.arange(batch + 1, device=self.device, dtype=torch.int32) * cap
        self.saved = {}
        self.grouped = grouped
        self.banks = {}
        self.layer_types = tuple(layer.layer_type for layer in body.layers)
        if grouped:
            cache = DynamicCache(config=body.config)
            for kind, layer in zip(self.layer_types, cache.layers, strict=True):
                expected = LinearAttentionLayer if kind == "linear_attention" else DynamicLayer
                if type(layer) is not expected:
                    raise ValueError("grouped export requires the verified dynamic cache layout")
        rope = tuple(t[:, :cap] for t in tables)

        def run():
            x = self.buffer("hidden", (batch, cap, self.config.hidden_size))
            x.copy_(body.embed_tokens(self.ids))
            end = self.offsets[1:].long()
            layout = self.packing(end) if self.mask is not None else None
            for i, decoder in enumerate(body.layers):
                if fuse_norm:
                    h, a = self.norm_encode(x, decoder.input_layernorm,
                                            keep_bf16=decoder.layer_type == "linear_attention")
                else:
                    h = self.norm(x, decoder.input_layernorm)
                    if self.mask is not None and decoder.layer_type == "linear_attention":
                        h.mul_(self.mask[:, :, None])
                    a = self.encode(h)
                if decoder.layer_type == "linear_attention":
                    delta = self.recurrence(decoder.linear_attn, h, a, end, i)
                else:
                    delta = self.attention(decoder.self_attn, a, rope, i, layout)
                mlp = decoder.mlp
                svd = getattr(mlp.gate_up, "svd_prefill", None)
                if i == len(body.layers) - 1:
                    # Keep the prefill projection route for the selected row.
                    x.add_(delta)
                    last = self.buffer("selected", (batch, 32 // batch, x.size(-1)))
                    last[:, :1].copy_(x.index_select(1, end - 1))
                    x = last
                    svd = None
                    mlp_input = self.encode(self.norm(x, decoder.post_attention_layernorm))
                elif svd is not None:
                    x.add_(delta)
                    mlp_input = self.norm(x, decoder.post_attention_layernorm)
                elif fuse_norm:
                    _, mlp_input = self.norm_encode(x, decoder.post_attention_layernorm, delta=delta)
                else:
                    x.add_(delta)
                    mlp_input = self.encode(self.norm(x, decoder.post_attention_layernorm))
                if svd is None:
                    pair = self.project(mlp.gate_up, mlp_input, "gate_up")
                else:
                    shape = (*x.shape[:-1], mlp.gate_up.out_features)
                    pair = svd(mlp_input, self.buffer("gate_up", shape), self.buffers)
                rows, mid = batch * x.size(1), mlp.down_proj.in_features
                down = getattr(mlp, "wide_residual_down", None)
                if down is not None and rows >= down.minimum_rows:
                    x.add_(down(pair, self.buffer))
                else:
                    mid_codes = self.buffer("mid_codes", (rows, mid), torch.float8_e4m3fn)
                    _swiglu_encode[(rows, triton.cdiv(mid, 256))](pair, mid_codes.view(torch.uint8), rows, mid, 256)
                    x.add_(self.project(mlp.down_proj, mid_codes, "mlp_out"))
            last_hidden = self.buffer("last_hidden", (batch, 1, x.size(-1)))
            last_hidden.copy_(x[:, :1])
            logits = model.lm_head(self.norm(last_hidden, body.norm))
            self.logits = self.buffer("logits", logits.shape, logits.dtype)
            self.logits.copy_(logits)

        # Triton and the FlashInfer driver inspect pointers during capture. All
        # kernel-facing scratch comes from this eager pass and is reused by layer.
        run()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            run()

    def buffer(self, name, shape, dtype=torch.bfloat16):
        key = (name, tuple(shape), dtype)
        if key not in self.buffers:
            self.buffers[key] = torch.zeros(shape, device=self.device, dtype=dtype)
        return self.buffers[key]

    def norm(self, x, norm, name="norm"):
        if norm not in self.gains:
            self.gains[norm] = 1 + norm.weight.detach().float()
        width = x.size(-1)
        dst = self.buffer(name, x.shape)
        _rms[(x.numel() // width,)](x, self.gains[norm], dst, width, norm.eps,
                                     triton.next_power_of_2(width), enable_fp_fusion=False)
        return dst

    def norm_encode(self, x, norm, delta=None, keep_bf16=False):
        width = x.size(-1)
        rows = x.numel() // width
        h = self.buffer("norm", x.shape) if keep_bf16 else x
        a = self.buffer("codes", (rows, width), torch.float8_e4m3fn)
        if norm not in self.gains:
            self.gains[norm] = 1 + norm.weight.detach().float()
        _prefix_norm_encode[(rows,)](x, x if delta is None else delta, self.gains[norm], h,
                                     a.view(torch.uint8), width, norm.eps, delta is not None,
                                     keep_bf16, triton.next_power_of_2(width), enable_fp_fusion=False)
        return h, a

    def encode(self, x):
        width = x.size(-1)
        a = self.buffer("codes", (x.numel() // width, width), torch.float8_e4m3fn)
        _encode[(triton.cdiv(a.numel(), 512),)](x, a.view(torch.uint8), x.numel(), a.numel(), 512)
        return a

    def project(self, op, a, name):
        rows = a.size(0)
        out = self.buffer(name, (self.batch, rows // self.batch, op.out_features))
        if not (self.grouped and hasattr(op, "native_into") and op.native_into(a, out.view(rows, -1))):
            out.copy_(op.project_encoded(a, rows, out.shape[:-1], out.dtype))
        return out

    def state_buffer(self, name, index, shape):
        if not self.grouped:
            return self.buffer((name, index), shape)
        key = (name, tuple(shape))
        if key not in self.banks:
            members = [i for i, kind in enumerate(self.layer_types) if kind == self.layer_types[index]]
            bank = self.buffer(("group", name), (len(members), *shape))
            self.banks[key] = (bank, {}, members)
        bank, used, members = self.banks[key]
        slot = members.index(index)
        used[index] = slot
        return bank[slot]

    def recurrence(self, layer, h, a, end, index):
        length, heads, dim = self.cap, layer.num_v_heads, layer.head_v_dim
        tokens = self.batch * length
        shape = (tokens, heads, dim)
        if hasattr(layer, "svd_input_pair"):
            columns = layer.in_proj_qkv.out_features + layer.in_proj_z.out_features
            out = self.buffer("joint_qkv_z", (self.batch, length, columns))
            mixed, gate = layer.svd_input_pair(h, out, self.buffers)
        else:
            mixed = self.project(layer.in_proj_qkv, a, "mixed")
            gate = self.project(layer.in_proj_z, a, "z")
        inp = mixed.transpose(1, 2)
        planes = self.buffer("planes", (3, *shape))
        fuse_qk = hasattr(layer, "normalized_qkv_prefill")
        if fuse_qk:
            layer.normalized_qkv_prefill(inp, layer.conv1d.weight, planes.view(3, self.batch, length, -1))
        else:
            _prefill[(triton.cdiv(length, 16), triton.cdiv(heads * dim, 64), self.batch * 3)](
                inp, layer.conv1d.weight, planes, length, self.batch, heads * dim,
                *inp.stride(), layer.conv_kernel_size, 16, 64)
        q, k, v = planes.unbind(0)
        beta = self.buffer("beta", (tokens, heads), torch.float32)
        g = self.buffer("decay", beta.shape, torch.float32)
        if hasattr(layer, "prefill_gates"):
            layer.prefill_gates(h, beta, g)
        else:
            beta.copy_(layer.in_proj_b(h).sigmoid().view(tokens, heads))
            g.copy_((-layer.A_log.float().exp() * F.softplus(layer.in_proj_a(h).float() + layer.dt_bias)).view(tokens, heads))
        offsets = self.offsets
        if self.batch > 1:
            # Running a fixed-capacity recurrence over the synthetic suffix leaves
            # the final state intact when both log decay and update weight are zero.
            suffix = torch.arange(length, device=self.device)[None, :, None] >= end
            beta.view(self.batch, length, heads).masked_fill_(suffix, 0)
            g.view(self.batch, length, heads).masked_fill_(suffix, 0)
            offsets = self.fixed_offsets
        if self.recurrence_plan is not None:
            # Triton receives the persistent device slot during CUDA async-pool capture.
            core, state = self.recurrence_plan(q, k, v, g, beta, self.offsets[1:])
        else:
            core = self.buffer("core", shape)
            state = self.buffer("state", (self.batch, heads, dim, dim), torch.float32)
            core.zero_()
            chunk_gated_delta_rule(q, k, v, g=g, beta=beta, cu_seqlens=offsets,
                                   output_final_state=True, output=core, output_state=state,
                                   use_qk_l2norm_in_kernel=not fuse_qk, backend="flashinfer",
                                   gate_domain="log", max_seqlen=length, use_cp=False)
        # Only the valid prefix contributes to the recurrence and convolution cache.
        taps = torch.arange(-layer.conv_kernel_size, 0, device=self.device)
        conv = mixed.index_select(1, end + taps).transpose(1, 2)
        conv_buffer = self.state_buffer("conv", index, conv.shape)
        rec_buffer = self.state_buffer("rec", index, state.shape)
        conv_buffer.copy_(conv)
        rec_buffer.copy_(state.transpose(-2, -1))
        self.saved[index] = ("linear", conv_buffer, rec_buffer)
        encoded = self.buffer("out_codes", (tokens, heads * dim), torch.float8_e4m3fn)
        rows = tokens * heads
        gap = gate.stride(1) - heads * dim
        _gated_encode[(triton.cdiv(rows, 16),)](core, gate, layer.norm.weight, encoded.view(torch.uint8),
                                                rows, rows, dim, layer.norm.eps, 16,
                                                triton.next_power_of_2(dim), Heads=heads if gap else 1, Gap=gap, num_warps=16)
        return self.project(layer.out_proj, encoded, "attn_out")

    def packing(self, end):
        batch, cap = self.batch, self.cap
        lengths = self.mask.sum(1, dtype=torch.int32)
        cu = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        start = end - lengths.long()
        flat = torch.arange(batch * cap, device=self.device)
        lane = (flat[:, None] >= cu[None, 1:]).sum(1).clamp_max(batch - 1)
        gather = (lane * cap + start[lane] + flat - cu[lane]).clamp(0, batch * cap - 1)
        scatter = (torch.arange(cap, device=self.device)[None, :] + cu[:-1, None] - start[:, None]).flatten()
        return cu, gather, scatter.clamp(0, batch * cap - 1)

    def attention(self, layer, a, rope, index, layout):
        d, length = layer.head_dim, self.cap
        paired = self.project(layer.q_proj, a, "attn_pair").view(self.batch, length, -1, 2 * d)
        q, gate = paired.chunk(2, -1)
        q_contiguous = self.buffer("query", q.shape)
        q_contiguous.copy_(q)
        q = self.norm(q_contiguous, layer.q_norm, "query_norm").transpose(1, 2)
        k = self.project(layer.k_proj, a, "key").view(self.batch, length, -1, d)
        k = self.norm(k, layer.k_norm, "key_norm").transpose(1, 2)
        v = self.project(layer.v_proj, a, "value").view(self.batch, length, -1, d).transpose(1, 2)
        rotate = type(layer).forward.__globals__["apply_rotary_pos_emb"]
        q, k = rotate(q, k, *rope)
        kb, vb = self.state_buffer("key", index, k.shape), self.state_buffer("value", index, v.shape)
        kb.copy_(k)
        vb.copy_(v)
        self.saved[index] = ("full", kb, vb)
        if layout is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=layer.scaling,
                                               enable_gqa=q.size(1) != k.size(1))
            y = y.transpose(1, 2).reshape(self.batch, length, -1)
        else:
            cu, gather, scatter = layout
            def pack(t):
                return t.transpose(1, 2).reshape(-1, t.size(1), d).index_select(0, gather)
            result, *_ = torch.ops.aten._flash_attention_forward.default(
                pack(q), pack(k), pack(v), cu, cu, length, length, 0.0, True, False, scale=layer.scaling)
            y = result.index_select(0, scatter).view(self.batch, length, -1)
            y = y.masked_fill(~self.mask[:, :, None], 0)
        gated = self.buffer("attn_gated", y.shape)
        gated.copy_(y * gate.reshape_as(y).sigmoid())
        return self.project(layer.o_proj, self.encode(gated), "attn_out")

    def replay(self, ids, mask):
        length = ids.size(1)
        self.ids[:, :length].copy_(ids)
        if self.mask is not None:
            self.mask.zero_()
            if mask is None:
                self.mask[:, :length].fill_(True)
            else:
                self.mask[:, :length].copy_(mask)
        self.offsets[1:].fill_(length)
        self.graph.replay()
        cache = DynamicCache(config=self.config)
        if self.grouped:
            self.export_banks(cache, length)
            return self.logits.clone(), cache
        for i, (kind, left, right) in self.saved.items():
            if kind == "linear":
                cache.update_conv_state(left, i)
                cache.update_recurrent_state(right, i)
            else:
                cache.update(left[:, :, :length].clone(), right[:, :, :length].clone(), i)
        return self.logits.clone(), cache

    def export_banks(self, cache, length):
        for (name, _), (bank, used, _) in self.banks.items():
            kv = name in ("key", "value")
            live = bank[..., :length, :] if kv else bank
            owned = live.clone(memory_format=torch.contiguous_format)
            for index, slot in used.items():
                layer = cache.layers[index]
                view = owned[slot]
                layer.device, layer.dtype = view.device, view.dtype
                if name == "conv":
                    layer.conv_states = view
                    layer.max_batch_size, layer.conv_kernel_size = view.size(0), view.size(-1)
                    layer.is_conv_states_initialized = layer.has_previous_state = True
                elif name == "rec":
                    layer.recurrent_states = view
                    layer.is_recurrent_states_initialized = True
                else:
                    if name == "key":
                        layer.keys = view
                    else:
                        layer.values = view
                    layer.is_initialized = True


class TextPrefill:
    def __init__(self, model, tables, widths, maximum, grouped=False, batches=(1,), fuse_norm=False):
        self.model, self.tables = model, tables
        self.widths, self.maximum = widths, maximum
        self.fuse_norm = fuse_norm
        self.graphs = {batch: {} for batch in batches}
        self.grouped = grouped
        body = model.model.language_model
        for decoder in body.layers:
            if decoder.layer_type == "linear_attention":
                layer = decoder.linear_attn
                if (not hasattr(layer, "prefill_input_pair") or not hasattr(layer, "prefill_output")
                        or layer.num_k_heads != layer.num_v_heads or layer.head_k_dim != layer.head_v_dim):
                    raise ValueError("whole-prefix capture needs the encoded equal-head recurrence")
            elif decoder.layer_type != "full_attention":
                raise ValueError("unknown whole-prefix attention type")

    def __call__(self, ids, mask):
        batch, length = ids.shape
        if batch not in self.graphs or (batch == 1 and mask is not None):
            return None
        graphs = self.graphs[batch]
        cap = next((w for w in self.widths if w * 3 <= length * 4 and length <= w), None)
        # Extra physical rows in a batched projection can amplify small layer
        # differences over the full depth. Keep the eager shape for mixed lengths.
        if cap is None or (batch > 1 and length != cap):
            return None
        if mask is not None:
            if mask.shape != ids.shape or mask.dtype not in (torch.bool, torch.long):
                return None
            for row in mask.tolist():
                n = sum(row)
                if not 0 < n <= length or any(row[:length - n]) or any(v != 1 for v in row[length - n:]):
                    return None
        if cap not in graphs:
            if len(graphs) >= self.maximum:
                return None
            graphs[cap] = PrefixGraph(self.model, self.tables, cap, self.grouped, batch, self.fuse_norm and batch == 1)
        return graphs[cap].replay(ids, mask)
