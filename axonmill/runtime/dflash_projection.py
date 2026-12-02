"""Pack the context and noise key/value projections of a dense DFlash drafter."""

from types import MethodType

import torch
from torch import nn


def _attention(layer, hidden_states, target_hidden, position_embeddings, attention_mask=None,
               past_key_values=None, cache_position=None, **kwargs):
    from dflash.model import apply_rotary_pos_emb
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

    batch, width, _ = hidden_states.shape
    shape = (batch, width, -1, layer.head_dim)
    query = layer.q_norm(layer.q_proj(hidden_states).view(shape)).transpose(1, 2)
    both = torch.cat((target_hidden, hidden_states), dim=1)
    packed = layer.kv_proj(both).reshape(batch, both.shape[1], 2, -1, layer.head_dim)
    key, value = packed.unbind(2)
    key = layer.k_norm(key).transpose(1, 2)
    value = value.transpose(1, 2)
    cos, sin = position_embeddings
    query, key = apply_rotary_pos_emb(query, key, cos, sin)
    if past_key_values is not None:
        key, value = past_key_values.update(key, value, layer.layer_idx,
                                            {'sin': sin, 'cos': cos, 'cache_position': cache_position})
    out, weights = ALL_ATTENTION_FUNCTIONS['sdpa'](
        layer, query, key, value, attention_mask, dropout=0.0,
        scaling=layer.scaling, sliding_window=None, **kwargs)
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
