"""Run masked full attention with grouped query rows and one copy of each KV head."""

from copy import copy

from torch.nn import functional as F
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward


def _scope_mask(module, args, kwargs):
    mask = kwargs.get("attention_mask")
    if getattr(mask, "ndim", None) == 4 and not module.training:
        kwargs["axonmill_mask_rows"] = {}
    return args, kwargs


def masked_query_attention(module, query, key, value, attention_mask, **kwargs):
    # The dictionary lives for one body call. Captured graphs replay its single repeat.
    rows = kwargs.pop("axonmill_mask_rows", None)
    batch, heads, span, dim = query.shape
    kv_heads = key.shape[1]
    if (attention_mask is None or heads == kv_heads or attention_mask.ndim != 4
            or attention_mask.shape[1:3] != (1, span) or kwargs.get("position_bias") is not None
            or kwargs.get("dropout", 0) or module.training):
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    # Every query in the group attends to the same KV head. Preserve row order
    # and repeat the per-position mask across its queries, including padded slots.
    groups = heads // kv_heads
    packed = query.reshape(batch, kv_heads, groups * span, dim)
    if rows is None:
        mask = attention_mask.repeat(1, 1, groups, 1)
    else:
        entry = rows.get(groups)
        if entry is None or entry[0] is not attention_mask:
            entry = (attention_mask, attention_mask.repeat(1, 1, groups, 1))
            rows[groups] = entry
        mask = entry[1]
    output = F.scaled_dot_product_attention(packed, key, value, attn_mask=mask,
                                            scale=kwargs.get("scaling"))
    return output.reshape(batch, heads, span, dim).transpose(1, 2).contiguous(), None


def bind(model):
    config = model.config.get_text_config()
    if (config.model_type != "qwen3" or config._attn_implementation != "sdpa"
            or any(kind != "full_attention" for kind in config.layer_types)
            or config.num_attention_heads % config.num_key_value_heads):
        raise ValueError("masked query grouping requires dense Qwen3 SDPA with divisible query groups")

    _bind_full_layers(model.model.layers, config)


def bind_hybrid(body):
    config = body.config
    if (config.model_type != "qwen3_5_text" or config._attn_implementation != "sdpa"
            or config.num_attention_heads % config.num_key_value_heads):
        raise ValueError("masked hybrid query grouping requires Qwen3.5 text SDPA with divisible query groups")
    layers = (layer for kind, layer in zip(config.layer_types, body.layers, strict=True)
              if kind == "full_attention")
    _bind_full_layers(layers, config)


def _bind_full_layers(layers, config):
    name = "axonmill_masked_query_groups"
    AttentionInterface.register(name, masked_query_attention)
    # Only the leaf attention modules dispatch through this implementation.
    # The body's mask builder and all other models keep their original backend.
    attention_config = copy(config)
    attention_config._attn_implementation = name
    for layer in layers:
        layer.self_attn.config = attention_config


def bind_shared(model):
    """Expand an explicit 4-D verifier mask once per group count in a forward."""
    bind(model)
    model.model.register_forward_pre_hook(_scope_mask, with_kwargs=True)
