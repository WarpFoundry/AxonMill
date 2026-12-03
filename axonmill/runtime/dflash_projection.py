"""Pack the context and noise key/value projections of a dense DFlash drafter."""

from types import MethodType

import torch
from torch import nn


def _attention(layer, hidden_states, target_hidden, position_embeddings, attention_mask=None,
               past_key_values=None, cache_position=None, **kwargs):
    query = layer.q_proj(hidden_states)
    packed = layer.kv_proj(torch.cat((target_hidden, hidden_states), dim=1))
    return attend(layer, query, packed, position_embeddings, attention_mask, past_key_values, cache_position, kwargs)


def attend(layer, query, packed, rotation, mask, cache, cache_position, kwargs):
    from dflash.model import apply_rotary_pos_emb
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

    batch, width, _ = query.shape
    query = layer.q_norm(query.view(batch, width, -1, layer.head_dim)).transpose(1, 2)
    packed = packed.reshape(batch, packed.shape[1], 2, -1, layer.head_dim)
    key, value = packed.unbind(2)
    key = layer.k_norm(key).transpose(1, 2)
    value = value.transpose(1, 2)
    cos, sin = rotation
    query, key = apply_rotary_pos_emb(query, key, cos, sin)
    if cache is not None:
        key, value = cache.update(key, value, layer.layer_idx,
                                            {'sin': sin, 'cos': cos, 'cache_position': cache_position})
    if mask is None and (layer.is_causal or layer.sliding_window is not None):
        from dflash.model import _attention_mask
        mask = _attention_mask(query, key, is_causal=layer.is_causal, sliding_window=layer.sliding_window)
    out, weights = ALL_ATTENTION_FUNCTIONS['sdpa'](
        layer, query, key, value, mask, dropout=0.0,
        scaling=layer.scaling, sliding_window=layer.sliding_window, **kwargs)
    return layer.o_proj(out.reshape(batch, width, -1)), weights


def bind(draft):
    from dflash.model import Qwen3DFlashAttention

    layers = [block.self_attn for block in draft.layers]
    for layer in layers:
        if (type(layer) is not Qwen3DFlashAttention or layer.is_causal or layer.sliding_window is not None
                or layer.training or any(type(p) is not nn.Linear or p.bias is not None
                                         for p in (layer.k_proj, layer.v_proj))):
            raise ValueError('packed DFlash KV requires dense, noncausal, bias-free draft attention')
    for layer in layers:
        key, value = layer.k_proj, layer.v_proj
        packed = nn.Linear(key.in_features, 2 * key.out_features, bias=False,
                           device='meta', dtype=key.weight.dtype)
        packed.weight = nn.Parameter(torch.cat((key.weight, value.weight)), requires_grad=False)
        del layer.k_proj, layer.v_proj
        layer.kv_proj = packed
        layer.forward = MethodType(_attention, layer)
    return len(layers)
