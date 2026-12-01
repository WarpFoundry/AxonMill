"""Group independent projections into a single matrix multiplication."""

from types import MethodType

import torch
from torch import nn

from .mlp_contract import plain_call, standard_mlp


def bind(model, root, stage):
    count = 0

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, -1)
        return self.down_proj(self.act_fn(g) * u)

    for layer in list(model.modules()):
        if not all(
            hasattr(layer, k) for k in ("up_proj", "gate_proj", "down_proj", "act_fn")
        ):
            continue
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
        layer.forward = MethodType(forward, layer)
        count += 1
    if not count:
        raise ValueError("no gated projections matched")
    return {"operator": "grouped-gate-up", "bound_layers": count}
