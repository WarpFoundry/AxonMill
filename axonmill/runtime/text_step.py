"""Run a cached text-only decode step with the package's original RoPE and logits head."""

from functools import wraps
import json
import sys

import torch
from transformers.cache_utils import DynamicCache


def bind(model, root, stage):
    body = model.model.language_model
    cfg = body.config
    if (not hasattr(body, "_axon_stack") or body.rotary_emb.rope_type != "default"
            or cfg._attn_implementation != "sdpa" or getattr(cfg, "sliding_window", None)
            or getattr(cfg, "attention_chunk_size", None)):
        raise ValueError("text step requires static RoPE and causal full-context SDPA")
    limit = json.loads((root / "muxrt_model.json").read_text())["targets"]["cuda"]["context"]
    limit = min(limit, cfg.max_position_embeddings)
    device = body.embed_tokens.weight.device
    positions = torch.arange(limit, device=device).view(1, -1)
    tables = body.rotary_emb(body.embed_tokens.weight, positions)
    prefix = None
    if "prefill_widths" in stage:
        from .text_prefill import TextPrefill
        prefix = TextPrefill(model, tables, [w for w in stage["prefill_widths"] if w <= limit], stage["max_graphs"],
                             stage.get("grouped_export", False), stage.get("prefill_batches", [1]),
                             fuse_norm=stage.get("fuse_prefix_norm", False))
    original = model.forward
    output_class = sys.modules[type(model).__module__].Qwen3_5CausalLMOutputWithPast
    owner = object()
    allowed = {"input_ids", "attention_mask", "past_key_values", "use_cache", "logits_to_keep"}

    @wraps(original)
    def forward(*args, **kwargs):
        ids = kwargs.get("input_ids")
        cache = kwargs.get("past_key_values")
        mask = kwargs.get("attention_mask")
        plain = (not args and kwargs.keys() <= allowed and kwargs.get("use_cache") is True
                 and type(kwargs.get("logits_to_keep")) is int and kwargs["logits_to_keep"] == 1
                 and not model.training and not torch.is_grad_enabled() and model.config.return_dict
                 and not cfg.output_attentions and not cfg.output_hidden_states
                 and model.model.rope_deltas is None and ids is not None and ids.ndim == 2)
        if plain and prefix is not None and cache is None:
            fresh = prefix(ids, mask)
            if fresh is not None:
                logits, cache = fresh
                cache._axon_text_owner = owner
                return output_class(logits=logits, past_key_values=cache)
        if (plain and ids.size(1) == 1 and type(cache) is DynamicCache
                and getattr(cache, "_axon_text_owner", None) is owner
                and ids.size(0) in body._axon_stack.batches):
            pos = cache.get_seq_length()
            batch = ids.size(0)
            if (0 < pos < limit and (mask is None or
                    (mask.shape == (batch, pos + 1) and mask.dtype in (torch.bool, torch.long)))):
                hidden = body.embed_tokens(ids)
                rotary = tuple(table[:, pos:pos + 1].expand(batch, -1, -1) for table in tables)
                flags = mask[:, None, None, :].bool() if mask is not None else None
                value = body._axon_stack(hidden, rotary, flags, None, cache, True, {})
                if value is not None:
                    return output_class(logits=model.lm_head(body.norm(value)), past_key_values=cache)
        result = original(*args, **kwargs)
        if plain and cache is None and type(result.past_key_values) is DynamicCache:
            result.past_key_values._axon_text_owner = owner
        elif cache is not None and not plain and getattr(cache, "_axon_text_owner", None) is owner:
            del cache._axon_text_owner
        return result

    model.forward = forward
    return dict(operator="cached-text-step", rotary_positions=limit)
