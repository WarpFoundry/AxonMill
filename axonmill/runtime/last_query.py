"""Evaluate only the requested last query while filling every final-layer KV cache entry."""

from contextvars import ContextVar
from functools import wraps

import torch
from transformers.cache_utils import DynamicLayer

from .kv_append import install
from .split_decode import attend_one


def bind(model, root, stage):
    body = model.model.language_model
    decoder = body.layers[-1]
    attn = getattr(decoder, "self_attn", None)
    if (type(model).__name__ != stage["model"] or type(decoder).__name__ != stage["decoder"]
            or type(attn).__name__ != stage["attention"] or decoder.layer_type != "full_attention"
            or not hasattr(decoder.mlp, "gate_up") or not hasattr(attn.q_proj, "project_encoded")):
        raise ValueError("last-query prefill requires the verified packed full-attention terminal block")
    original = decoder.forward
    entry = model.forward
    active = ContextVar("axon_last_query", default=False)
    rotate = type(attn).forward.__globals__["apply_rotary_pos_emb"]
    allowed = {"input_ids", "attention_mask", "use_cache", "logits_to_keep", "past_key_values"}

    @wraps(entry)
    def call(*args, **kwargs):
        ids = kwargs.get("input_ids")
        enable = (not args and kwargs.keys() <= allowed and kwargs.get("use_cache") is True
                  and type(kwargs.get("logits_to_keep")) is int and kwargs["logits_to_keep"] == 1
                  and kwargs.get("past_key_values") is None and ids is not None and ids.ndim == 2
                  and ids.size(0) in (1, 4) and ids.size(1) >= 64 and not model.training
                  and not torch.is_grad_enabled() and not body.config.output_hidden_states
                  and not body.config.output_attentions)
        token = active.set(enable)
        try:
            return entry(*args, **kwargs)
        finally:
            active.reset(token)

    def project_last(layer, x):
        # The deployed model selects W4A8 for 1/4-row decode. Preserve the
        # prefill FP8 path for these selected rows, including in the MLP.
        batch, _, width = x.shape
        padded = torch.nn.functional.pad(x.reshape(batch, width), (0, 0, 0, 32 - batch))
        return layer(padded)[:batch].reshape(batch, 1, -1)

    @wraps(original)
    def forward(hidden_states, position_embeddings, attention_mask=None, position_ids=None,
                past_key_values=None, **kwargs):
        x = hidden_states
        batch, width, _ = x.shape
        mask = attention_mask
        state = past_key_values.layers[attn.layer_idx] if active.get() and past_key_values is not None else None
        if (type(state) is not DynamicLayer or state.is_initialized or x.dtype != torch.bfloat16
                or attn.config._attn_implementation != "sdpa" or width > 8192
                or (mask is not None and (mask.ndim != 4 or mask.size(-1) != width
                    or mask.size(-2) not in (1, width) or mask.size(0) not in (1, batch)
                    or mask.size(1) != 1 or not (mask.dtype == torch.bool or mask.is_floating_point())))):
            return original(x, position_embeddings, attention_mask=mask, position_ids=position_ids,
                            past_key_values=past_key_values, **kwargs)
        h = decoder.input_layernorm(x)
        d = attn.head_dim
        projected = project_last(attn.q_proj, h[:, -1:])
        query, gate = projected.reshape(batch, 1, -1, d * 2).chunk(2, -1)
        query = attn.q_norm(query).transpose(1, 2)
        keys = attn.k_norm(attn.k_proj(h).view(batch, width, -1, d)).transpose(1, 2)
        values = attn.v_proj(h).view(batch, width, -1, d).transpose(1, 2)
        cos, sin = position_embeddings
        _, keys = rotate(keys[:, :0], keys, cos, sin)
        query, _ = rotate(query, keys[:, :0, -1:], cos[:, -1:], sin[:, -1:])
        install(state, getattr(state, "_axon_kv_block", 128))
        keys, values = past_key_values.update(keys, values, attn.layer_idx)
        last_mask = None if mask is None else mask[:, :, -1:]
        mixed = attend_one(query, keys, values, last_mask, attn.scaling)
        if mixed is None:
            mixed = torch.nn.functional.scaled_dot_product_attention(
                query, keys, values, attn_mask=last_mask, scale=attn.scaling,
                enable_gqa=query.size(1) != keys.size(1)).transpose(1, 2)
        residual = x[:, -1:] + project_last(attn.o_proj, mixed.reshape(batch, 1, -1) * gate.reshape(batch, 1, -1).sigmoid())
        return residual + project_last(decoder.mlp, decoder.post_attention_layernorm(residual))

    decoder.forward = forward
    model.forward = call
    return dict(operator="last-query-prefill", layer=attn.layer_idx)
