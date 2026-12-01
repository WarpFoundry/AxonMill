"""Group independent projections into a single matrix multiplication."""

from types import MethodType
import torch
from torch import nn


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
            not all(isinstance(x, nn.Linear) and x.bias is None for x in (g, u))
            or g.weight.shape != u.weight.shape
        ):
            raise ValueError("unsupported grouped projection")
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
