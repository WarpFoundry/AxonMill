"""Capture fresh singleton text prefill with a device length and request-owned caches."""

import torch
import triton
from torch.nn import functional as F

from .fp8 import _encode, _swiglu_encode
from .gdn_conv_layout import _prefill
from .gdn_prefill_precision import _gated_encode
from .norm import _rms
from flashinfer.gdn_prefill import chunk_gated_delta_rule
from transformers.cache_utils import DynamicCache


class PrefixGraph:
    def __init__(self, model, tables, cap):
        body = model.model.language_model
        self.config = body.config
        self.cap = cap
        self.device = body.embed_tokens.weight.device
        self.buffers = {}
        self.gains = {}
        self.ids = torch.zeros((1, cap), device=self.device, dtype=torch.long)
        self.offsets = torch.tensor([0, cap], device=self.device, dtype=torch.int32)
        self.saved = {}
        rope = tuple(t[:, :cap] for t in tables)

        def run():
            x = self.buffer("hidden", (1, cap, self.config.hidden_size))
            x.copy_(body.embed_tokens(self.ids))
            end = self.offsets[1:].long()
            for i, decoder in enumerate(body.layers):
                h = self.norm(x, decoder.input_layernorm)
                a = self.encode(h)
                if decoder.layer_type == "linear_attention":
                    delta = self.recurrence(decoder.linear_attn, h, a, end, i)
                else:
                    delta = self.attention(decoder.self_attn, a, rope, i)
                x.add_(delta)
                if i == len(body.layers) - 1:
                    # Keep the prefill projection route for the selected row.
                    last = self.buffer("selected", (1, 32, x.size(-1)))
                    last[:, :1].copy_(x.index_select(1, end - 1))
                    x = last
                h = self.norm(x, decoder.post_attention_layernorm)
                mlp = decoder.mlp
                pair = self.project(mlp.gate_up, self.encode(h), "gate_up")
                rows, mid = x.size(1), mlp.down_proj.in_features
                mid_codes = self.buffer("mid_codes", (rows, mid), torch.float8_e4m3fn)
                _swiglu_encode[(rows, triton.cdiv(mid, 256))](pair, mid_codes.view(torch.uint8), rows, mid, 256)
                x.add_(self.project(mlp.down_proj, mid_codes, "mlp_out"))
            logits = model.lm_head(self.norm(x[:, :1], body.norm))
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

    def encode(self, x):
        width = x.size(-1)
        a = self.buffer("codes", (x.numel() // width, width), torch.float8_e4m3fn)
        _encode[(triton.cdiv(a.numel(), 512),)](x, a.view(torch.uint8), x.numel(), a.numel(), 512)
        return a

    def project(self, op, a, name):
        rows = a.size(0)
        out = self.buffer(name, (1, rows, op.out_features))
        out.copy_(op.project_encoded(a, rows, (1, rows), out.dtype))
        return out

    def recurrence(self, layer, h, a, end, index):
        length, heads, dim = self.cap, layer.num_v_heads, layer.head_v_dim
        shape = (length, heads, dim)
        mixed = self.project(layer.in_proj_qkv, a, "mixed")
        gate = self.project(layer.in_proj_z, a, "z")
        inp = mixed.transpose(1, 2)
        planes = self.buffer("planes", (3, *shape))
        _prefill[(triton.cdiv(length, 16), triton.cdiv(heads * dim, 64), 3)](
            inp, layer.conv1d.weight, planes, length, 1, heads * dim,
            *inp.stride(), layer.conv_kernel_size, 16, 64)
        q, k, v = planes.unbind(0)
        beta = self.buffer("beta", (length, heads), torch.float32)
        g = self.buffer("decay", beta.shape, torch.float32)
        beta.copy_(layer.in_proj_b(h).sigmoid()[0])
        g.copy_((-layer.A_log.float().exp() * F.softplus(layer.in_proj_a(h).float() + layer.dt_bias))[0])
        core = self.buffer("core", shape)
        state = self.buffer("state", (1, heads, dim, dim), torch.float32)
        core.zero_()
        chunk_gated_delta_rule(q, k, v, g=g, beta=beta, cu_seqlens=self.offsets,
                               output_final_state=True, output=core, output_state=state,
                               use_qk_l2norm_in_kernel=True, backend="flashinfer",
                               gate_domain="log", max_seqlen=length, use_cp=False)
        # Only the valid prefix contributes to the recurrence and convolution cache.
        taps = torch.arange(-layer.conv_kernel_size, 0, device=self.device)
        conv = mixed.index_select(1, end + taps).transpose(1, 2)
        conv_buffer = self.buffer(("conv", index), conv.shape)
        rec_buffer = self.buffer(("rec", index), state.shape)
        conv_buffer.copy_(conv)
        rec_buffer.copy_(state.transpose(-2, -1))
        self.saved[index] = ("linear", conv_buffer, rec_buffer)
        encoded = self.buffer("out_codes", (length, heads * dim), torch.float8_e4m3fn)
        rows = length * heads
        _gated_encode[(triton.cdiv(rows, 16),)](core, gate, layer.norm.weight, encoded.view(torch.uint8),
                                                rows, rows, dim, layer.norm.eps, 16,
                                                triton.next_power_of_2(dim), num_warps=16)
        return self.project(layer.out_proj, encoded, "attn_out")

    def attention(self, layer, a, rope, index):
        d, length = layer.head_dim, self.cap
        paired = self.project(layer.q_proj, a, "attn_pair").view(1, length, -1, 2 * d)
        q, gate = paired.chunk(2, -1)
        q_contiguous = self.buffer("query", q.shape)
        q_contiguous.copy_(q)
        q = self.norm(q_contiguous, layer.q_norm, "query_norm").transpose(1, 2)
        k = self.project(layer.k_proj, a, "key").view(1, length, -1, d)
        k = self.norm(k, layer.k_norm, "key_norm").transpose(1, 2)
        v = self.project(layer.v_proj, a, "value").view(1, length, -1, d).transpose(1, 2)
        rotate = type(layer).forward.__globals__["apply_rotary_pos_emb"]
        q, k = rotate(q, k, *rope)
        kb, vb = self.buffer(("key", index), k.shape), self.buffer(("value", index), v.shape)
        kb.copy_(k)
        vb.copy_(v)
        self.saved[index] = ("full", kb, vb)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=layer.scaling,
                                           enable_gqa=q.size(1) != k.size(1))
        y = y.transpose(1, 2).reshape(1, length, -1)
        gated = self.buffer("attn_gated", y.shape)
        gated.copy_(y * gate.reshape_as(y).sigmoid())
        return self.project(layer.o_proj, self.encode(gated), "attn_out")

    def replay(self, ids):
        length = ids.size(1)
        self.ids[:, :length].copy_(ids)
        self.offsets[1:].fill_(length)
        self.graph.replay()
        cache = DynamicCache(config=self.config)
        for i, (kind, left, right) in self.saved.items():
            if kind == "linear":
                cache.update_conv_state(left, i)
                cache.update_recurrent_state(right, i)
            else:
                cache.update(left[:, :, :length].clone(), right[:, :, :length].clone(), i)
        return self.logits.clone(), cache


class TextPrefill:
    def __init__(self, model, tables, widths, maximum):
        self.model, self.tables = model, tables
        self.widths, self.maximum = widths, maximum
        self.graphs = {}
        body = model.model.language_model
        for decoder in body.layers:
            if decoder.layer_type == "linear_attention":
                layer = decoder.linear_attn
                if (not hasattr(layer, "prefill_input_pair") or not hasattr(layer, "prefill_output")
                        or layer.num_k_heads != layer.num_v_heads or layer.head_k_dim != layer.head_v_dim):
                    raise ValueError("whole-prefix capture needs the encoded equal-head recurrence")
            elif decoder.layer_type != "full_attention":
                raise ValueError("unknown whole-prefix attention type")

    def __call__(self, ids):
        length = ids.size(1)
        cap = next((w for w in self.widths if w * 3 <= length * 4 and length <= w), None)
        if cap is None:
            return None
        if cap not in self.graphs:
            if len(self.graphs) >= self.maximum:
                return None
            self.graphs[cap] = PrefixGraph(self.model, self.tables, cap)
        return self.graphs[cap].replay(ids)
