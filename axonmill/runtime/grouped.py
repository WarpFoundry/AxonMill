"""Pack parallel decoder projections that read the same hidden state."""

import torch
from torch import nn


class Group:
    def __init__(self, linear, widths):
        self.linear = linear
        self.widths = widths
        self.input = None
        self.parts = {}

    def take(self, x, index):
        if self.input is not x or index not in self.parts:
            self.parts = dict(enumerate(self.linear(x).split(self.widths, -1)))
            self.input = x
        result = self.parts.pop(index)
        if not self.parts:
            self.input = None
        return result


class Projection(nn.Module):
    def __init__(self, group, index):
        super().__init__()
        self.group = group
        self.index = index

    def forward(self, x):
        return self.group.take(x, self.index)


def pack_group(layer, names, parts):
    widths = [p.out_features for p in parts]
    has_bias = parts[0].bias is not None
    linear = nn.Linear(parts[0].in_features, sum(widths), bias=has_bias, device="meta")
    linear.weight = nn.Parameter(torch.cat([p.weight for p in parts]), requires_grad=False)
    if has_bias:
        linear.bias = nn.Parameter(torch.cat([p.bias for p in parts]), requires_grad=False)
    layer.packed_projections = linear
    group = Group(linear, widths)
    for i, name in enumerate(names):
        setattr(layer, name, Projection(group, i))


def bind(model, root, stage):
    kinds = [
        ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
        ("q_proj", "k_proj", "v_proj"),
    ]
    groups = 0
    for layer in list(model.modules()):
        for names in kinds:
            if not all(isinstance(getattr(layer, n, None), nn.Linear) for n in names):
                continue
            parts = [getattr(layer, n) for n in names]
            if any(
                p.bias is not None or p.in_features != parts[0].in_features
                for p in parts
            ):
                continue
            pack_group(layer, names, parts)
            groups += 1
    if not groups:
        raise ValueError("no supported sets of parallel projections")
    return {"operator": "grouped-projections", "bound_groups": groups}
