"""Group independent projections into a single matrix multiplication."""

from types import MethodType

import torch
from torch import nn

from .mlp_contract import plain_call, standard_mlp


def grouped_gate_forward(layer, x):
    gate, up = layer.gate_up(x).chunk(2, -1)
    return layer.down_proj(layer.act_fn(gate) * up)


def bind(model, root, stage):
    count = 0

    # Holding every child module here would keep all superseded GPU weights alive
    # until the last layer is packed. Only the parent modules need to survive.
    layers = [layer for layer in model.modules() if all(
        hasattr(layer, k) for k in ("up_proj", "gate_proj", "down_proj", "act_fn"))]
    for layer in layers:
        g, u = layer.gate_proj, layer.up_proj
        if (
            not all(type(x) is nn.Linear and x.bias is None and plain_call(x) for x in (g, u))
            or g.weight.shape != u.weight.shape
            or (g.weight.dtype, g.weight.device) != (u.weight.dtype, u.weight.device)
            or not standard_mlp(layer)
        ):
            continue
        linear = nn.Linear(
            g.in_features,
            2 * g.out_features,
            bias=False,
            device="meta",
            dtype=g.weight.dtype,
        )
        linear.weight = nn.Parameter(
            torch.cat([g.weight, u.weight]), requires_grad=False
        )
        del layer.gate_proj, layer.up_proj
        layer.gate_up = linear
        layer.forward = MethodType(grouped_gate_forward, layer)
        count += 1
    if not count:
        raise ValueError("no gated projections matched")
    return {"operator": "grouped-gate-up", "bound_layers": count}


def bind_qwen3(model, *, gate_up=True):
    """Pack BF16 Q/K/V for stock dense Qwen3 while retaining its attention implementation."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

    from .grouped import pack_group

    cfg = model.config.get_text_config()
    if cfg.model_type != "qwen3":
        raise ValueError("Qwen3 projection packing requires a dense qwen3 text model")
    layers = [layer for layer in model.modules() if type(layer) is Qwen3Attention]
    if len(layers) != cfg.num_hidden_layers or not layers:
        raise ValueError("the release does not expose the expected Qwen3 attention layers")

    names = ("q_proj", "k_proj", "v_proj")
    for layer in layers:
        parts = [getattr(layer, n) for n in names]
        widths = (cfg.num_attention_heads * layer.head_dim, cfg.num_key_value_heads * layer.head_dim,
                  cfg.num_key_value_heads * layer.head_dim)
        if not plain_call(layer) or not all(
            type(proj) is nn.Linear and plain_call(proj) and proj.weight.dtype == torch.bfloat16
            and proj.weight.device == parts[0].weight.device and proj.in_features == cfg.hidden_size
            and proj.out_features == width and (proj.bias is not None) == cfg.attention_bias
            for proj, width in zip(parts, widths)
        ):
            raise ValueError("expected plain BF16 Qwen3 attention projections")
    mlps = bind(model, None, {})["bound_layers"] if gate_up else 0
    for layer in layers:
        pack_group(layer, names, [getattr(layer, n) for n in names])
    return {"operator": "qwen3-bf16-packed-projections", "attention_layers": len(layers),
            "mlp_layers": mlps}
