"""Resume a Qwen3.5 text prefill from a request-owned layer boundary."""

from time import perf_counter
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask


def bind(decoder, group, *, check_urgent_each_layer=False):
    yield_requested = getattr(decoder, "yield_requested", None)
    from .dense_verifier import CursorCache

    if type(group) is not int or group < 1:
        raise ValueError("layers_per_check must be a positive integer")
    body = decoder.body
    cache_type = CursorCache if decoder.resident else DynamicCache
    kinds = body.config.layer_types
    depth = body.config.num_hidden_layers
    if body.config.model_type != "qwen3_5_text" or len(kinds) != depth or not set(kinds) <= {"linear_attention", "full_attention"}:
        raise ValueError("the layer prefill provider requires a Qwen3.5 hybrid text decoder")

    def advance(state, budget_ms):
        start = perf_counter()
        cursor = getattr(state, "prefill_cursor", None)
        if cursor is None:
            cache = cache_type(config=body.config)
            hidden = body.embed_tokens(state.ids)
            positions = torch.arange(state.ids.size(1), device=hidden.device)[None]
            mask = create_causal_mask(config=body.config, inputs_embeds=hidden, attention_mask=None,
                                      past_key_values=cache, position_ids=positions)
            rotation = body.rotary_emb(hidden, positions[None].expand(3, -1, -1))
            cursor = state.prefill_cursor = SimpleNamespace(cache=cache, hidden=hidden, positions=positions,
                                                          mask=mask, rotation=rotation, layer=0)
        first = cursor.layer
        while cursor.layer < depth:
            index = cursor.layer
            cursor.hidden = body.layers[index](
                cursor.hidden, position_embeddings=cursor.rotation,
                attention_mask=cursor.mask if kinds[index] == "full_attention" else None,
                position_ids=cursor.positions, past_key_values=cursor.cache, use_cache=True)
            cursor.layer += 1
            count = cursor.layer - first
            if cursor.layer < depth:
                boundary = count % group == 0
                urgent = yield_requested is not None and (boundary or check_urgent_each_layer) and yield_requested()
                if urgent or (boundary and budget_ms is not None and (perf_counter() - start) * 1000 >= budget_ms):
                    torch.cuda.current_stream(cursor.hidden.device).synchronize()
                    return dict(phase="prefill_layers", next_phase="prefill_layers",
                                work=dict(unit="layers", count=count))
        state.cache = cursor.cache
        state.verified_hidden = body.norm(cursor.hidden)
        del state.prefill_cursor
        return None

    return advance


def bind_responsive(decoder, group):
    """Let an urgent peer run at the next complete layer while keeping normal budget checks grouped."""
    return bind(decoder, group, check_urgent_each_layer=True)
