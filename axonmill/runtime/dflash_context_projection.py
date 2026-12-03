"""Materialize every first-generation DFlash layer's context KV with one strided GEMM."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .dflash_projection import attend


class ContextKV(nn.Module):
    def __init__(self, layers):
        super().__init__()
        first = layers[0]
        self.kv_width = 2 * first.k_proj.out_features
        rows = self.kv_width + first.q_proj.out_features
        weights = first.k_proj.weight.new_empty((len(layers), rows, first.k_proj.in_features))
        for i, layer in enumerate(layers):
            torch.cat((layer.k_proj.weight.detach(), layer.v_proj.weight.detach(),
                       layer.q_proj.weight.detach()), out=weights[i])
        self.weight = nn.Parameter(weights, requires_grad=False)

    def forward(self, features):
        batch, length, hidden = features.shape
        flat = features.reshape(1, batch * length, hidden).expand(self.weight.shape[0], -1, -1)
        kv = torch.bmm(flat, self.weight[:, :self.kv_width].transpose(1, 2))
        return kv.view(-1, batch, length, self.kv_width)


def attention(layer, hidden_states, target_hidden, position_embeddings, attention_mask=None,
              past_key_values=None, cache_position=None, **kwargs):
    projected = F.linear(hidden_states, layer.noise_weight)
    context = target_hidden[layer.layer_idx]
    width = context.shape[-1]
    kv = torch.cat((context, projected[:, :, :width]), dim=1)
    return attend(layer, projected[:, :, width:], kv, position_embeddings, attention_mask,
                  past_key_values, cache_position, kwargs)


def bind(draft):
    from dflash.model import DFlashDraftModel, Qwen3DFlashAttention

    layers = [block.self_attn for block in draft.layers]
    if type(draft) is not DFlashDraftModel or not layers:
        raise ValueError("expected a first-generation dense DFlash draft")
    for i, layer in enumerate(layers):
        if (type(layer) is not Qwen3DFlashAttention or layer.layer_idx != i or layer.training
                or layer.is_causal or layer.sliding_window is not None or any(
                    type(proj) is not nn.Linear or proj.bias is not None
                    for proj in (layer.q_proj, layer.k_proj, layer.v_proj))
                or layer.k_proj.weight.shape != layer.v_proj.weight.shape
                or layer.k_proj.weight.shape != layers[0].k_proj.weight.shape
                or layer.q_proj.weight.shape != layers[0].q_proj.weight.shape):
            raise ValueError("shared DFlash context projection needs uniform dense noncausal attention")
    context_kv = ContextKV(layers)
    draft.hidden_norm = nn.Sequential(draft.hidden_norm, context_kv)
    for i, layer in enumerate(layers):
        # This parameter is a view of the same storage as the cross-layer KV projection.
        layer.noise_weight = nn.Parameter(context_kv.weight[i], requires_grad=False)
        del layer.q_proj, layer.k_proj, layer.v_proj
        layer.forward = MethodType(attention, layer)
    return len(layers)
