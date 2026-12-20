"""Single-head spatial attention capture preserving checkpoint projection names."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def capture(model, inputs, destination=None):
    """Keep spatial exports runnable with stock Torch, including after reload."""
    program = torch.export.export(model, inputs, strict=False)
    for node in program.graph.nodes:
        if node.op == "call_function" and not str(node.target).startswith("aten."):
            raise ValueError(f"expected ATen spatial operations, got {node.target}")
    if destination is None:
        return program, program.module()
    torch.export.save(program, destination)
    return program, torch.export.load(destination).module()


def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    def heads(x):
        return x.flatten(2).transpose(1, 2).unsqueeze(1)
    out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
    return out.squeeze(1).transpose(1, 2).reshape_as(q).contiguous()


class SpatialAttention(nn.Module):
    def __init__(self, layer, width, *, legacy_names=False):
        super().__init__()
        if (layer.heads != 1 or layer.scale != width**-0.5 or not layer.residual_connection
                or layer.rescale_output_factor != 1 or layer.is_cross_attention
                or layer.spatial_norm is not None or layer.norm_q is not None or layer.norm_k is not None
                or len(layer.to_out) != 2 or layer.to_out[1].p != 0):
            raise ValueError("expected single-head residual spatial attention")
        self.group_norm = layer.group_norm
        projections = layer.to_q, layer.to_k, layer.to_v, layer.to_out[0]
        for linear in projections:
            if linear.weight.shape != (width, width) or linear.bias is None:
                raise ValueError("expected square spatial projections")
        self.legacy_names = legacy_names
        if legacy_names:
            self.query, self.key, self.value, self.proj_attn = projections
        else:
            self.to_q, self.to_k, self.to_v, self.to_out = layer.to_q, layer.to_k, layer.to_v, layer.to_out

    def forward(self, x, temb=None):
        def project(layer, data):
            return F.conv2d(data, layer.weight.unsqueeze(2).unsqueeze(3), layer.bias)
        if self.legacy_names:
            q, k, v, out = self.query, self.key, self.value, self.proj_attn
        else:
            q, k, v, out = self.to_q, self.to_k, self.to_v, self.to_out[0]
        y = self.group_norm(x)
        y = attention(project(q, y), project(k, y), project(v, y))
        return x + project(out, y)
