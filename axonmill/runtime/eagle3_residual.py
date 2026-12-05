"""Qwen3 BF16 target stack with unrounded residuals feeding fused RMS normalization."""

from types import MethodType

import torch


class ResidualTarget:
    def __init__(self, body, capacity, *, native_ops=False, grouped_query_rows=False):
        from flashinfer.norm import fused_add_rmsnorm, rmsnorm

        if body.config.model_type != "qwen3" or any(kind != "full_attention" for kind in body.config.layer_types):
            raise ValueError("fused EAGLE3 residual execution needs dense Qwen3 full attention")
        self.body = body
        self.config = body.config
        self.layers = body.layers
        self.embed_tokens = body.embed_tokens
        self.native_ops = native_ops
        self.grouped_query_rows = grouped_query_rows
        if native_ops:
            rotary = body.rotary_emb
            head_dim = body.layers[0].self_attn.head_dim
            if (rotary.rope_type != "default" or rotary.attention_scaling != 1
                    or rotary.inv_freq.numel() * 2 != head_dim):
                raise ValueError("the cached native RoPE path requires unscaled, full-head Qwen3 rotations")
            from flashinfer.rope import apply_rope_with_cos_sin_cache_inplace
            self.apply_rope = apply_rope_with_cos_sin_cache_inplace
            inv_freq = rotary.inv_freq.float()
            phase = torch.arange(capacity, device=inv_freq.device, dtype=torch.float32)[:, None] * inv_freq
            self.cos_sin = torch.cat((phase.cos(), phase.sin()), dim=-1)
            self.bind_gates(body)
        self.add_norm = fused_add_rmsnorm
        self.norm = rmsnorm

        def normalize(module, x):
            shape = x.shape
            return rmsnorm(x.contiguous().view(-1, shape[-1]), module.weight, module.variance_epsilon).view(shape)

        for layer in self.layers:
            for norm in (layer.self_attn.q_norm, layer.self_attn.k_norm):
                norm.forward = MethodType(normalize, norm)

    @staticmethod
    def bind_gates(model):
        if model.config.hidden_act != "silu":
            raise ValueError("the native packed EAGLE3 gate requires SiLU")
        from flashinfer.activation import silu_and_mul

        def mlp(layer, x):
            return layer.down_proj(silu_and_mul(layer.gate_up(x)))

        for layer in model.modules():
            if hasattr(layer, "gate_up") and hasattr(layer, "down_proj"):
                layer.forward = MethodType(mlp, layer)

    def attention(self, layer, x, positions, mask, cache):
        from torch.nn.functional import scaled_dot_product_attention
        attn = layer.self_attn
        b, n, _ = x.shape
        d = attn.head_dim
        if b != 1:
            raise ValueError("the EAGLE3 graph requires one request per verification")
        q, k, v = attn.packed_projections(x).split((self.config.num_attention_heads * d,
                                                   self.config.num_key_value_heads * d,
                                                   self.config.num_key_value_heads * d), dim=-1)
        q = attn.q_norm(q.reshape(-1, d)).view(n, -1)
        k = attn.k_norm(k.reshape(-1, d)).view(n, -1)
        self.apply_rope(positions.flatten(), q, k, d, self.cos_sin)
        q = q.view(b, n, -1, d).transpose(1, 2)
        k = k.view(b, n, -1, d).transpose(1, 2)
        v = v.reshape(b, n, -1, d).transpose(1, 2)
        k, v = cache.update(k, v, attn.layer_idx)
        out = scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and n > 1,
                                           enable_gqa=True, scale=attn.scaling)
        return attn.o_proj(out.transpose(1, 2).reshape(b, n, -1))

    def forward_tapped(self, ids, cache, taps, *, positions=None, mask=None):
        residual = self.embed_tokens(ids)
        width = residual.shape[-1]
        if positions is None:
            if cache.get_seq_length():
                raise ValueError("cached verification must provide positions and a causal mask")
            positions = torch.arange(ids.shape[1], device=ids.device)[None]
        rotation = None if self.native_ops else self.body.rotary_emb(residual, positions)
        flat = residual.view(-1, width)
        first_norm = self.layers[0].input_layernorm
        x = self.norm(flat, first_norm.weight, first_norm.variance_epsilon).view_as(residual)
        features = {}
        attention_kwargs = {"axonmill_mask_rows": {}} if self.grouped_query_rows and mask is not None else {}
        for idx, layer in enumerate(self.layers):
            if self.native_ops:
                attn = self.attention(layer, x, positions, mask, cache)
            else:
                attn, _ = layer.self_attn(x, position_embeddings=rotation, past_key_values=cache,
                                          position_ids=positions, attention_mask=mask, **attention_kwargs)
            post = layer.post_attention_layernorm
            self.add_norm(attn.view(-1, width), flat, post.weight, post.variance_epsilon)
            x = layer.mlp(attn)
            nxt = self.layers[idx + 1].input_layernorm if idx + 1 < len(self.layers) else self.body.norm
            self.add_norm(x.view(-1, width), flat, nxt.weight, nxt.variance_epsilon)
            if idx in taps:
                # Subsequent layers reuse the residual buffer in place.
                features[idx] = residual.clone()
        return x, tuple(features[idx] for idx in taps)
