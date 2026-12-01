"""Use one BF16 linear for four projections, preserving their output order."""

from types import MethodType
import torch
from torch import nn


def bind(model, root, stage):
    methods = {}
    count = 0
    for layer in list(model.modules()):
        cls = type(layer)
        if cls.__name__ not in stage["classes"]:
            continue
        names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        parts = [getattr(layer, name) for name in names]
        if not all(
            type(p) is nn.Linear
            and p.bias is None
            and p.weight.dtype == torch.bfloat16
            and p.in_features == parts[0].in_features
            and p.weight.device == parts[0].weight.device
            for p in parts
        ):
            raise ValueError(
                "packed input projections need compatible plain BF16 linears"
            )
        widths = tuple(p.out_features for p in parts)
        packed = nn.Linear(
            parts[0].in_features,
            sum(widths),
            bias=False,
            device="meta",
            dtype=torch.bfloat16,
        )
        packed.weight = nn.Parameter(
            torch.cat([p.weight.detach() for p in parts]), requires_grad=False
        )
        layer.packed_inputs = packed
        layer.packed_widths = widths
        for name in names:
            delattr(layer, name)
        if cls not in methods:
            path = root / f"packed_{cls.__name__}.py"
            scope = dict(cls.forward.__globals__)
            exec(compile(path.read_text(), str(path), "exec"), scope)
            methods[cls] = scope["forward"]
        layer.forward = MethodType(methods[cls], layer)
        count += 1
    if not count:
        raise ValueError("no packed input projections were bound")
    return dict(operator="gdn-packed-inputs", bound_layers=count)
