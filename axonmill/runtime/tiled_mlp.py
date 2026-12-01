"""Run long prefill MLPs in row tiles using the worker's shared on-device scratch."""

import json
from types import MethodType

import torch
import triton

from .fp8 import _encode, _swiglu_encode


def bind(model, root, stage):
    grant = json.loads((root / "muxrt_model.json").read_text())["targets"]["cuda"]
    if grant["max_sessions"] != 1:
        raise ValueError("shared tiled MLP storage requires one active worker session")
    tile = stage["rows"]
    scratch = {}
    def write(op, a, dst):
        if not op.native_into(a, dst):
            dst.copy_(op.project_encoded(a, a.size(0), (a.size(0),), dst.dtype))

    def wrap(layer):
        original = layer.forward
        hidden, mid = layer.gate_up.in_features, layer.down_proj.in_features
        def forward(_, x):
            rows = x.numel() // hidden
            if (x.ndim != 3 or x.size(-1) != hidden or x.size(1) <= 1
                    or x.dtype != torch.bfloat16 or not x.is_contiguous() or rows < 3 * tile):
                return original(x)
            key = (x.device, hidden, mid)
            if key not in scratch:
                scratch[key] = (
                    torch.empty((tile, hidden), device=x.device, dtype=torch.float8_e4m3fn),
                    torch.empty((tile, 2 * mid), device=x.device, dtype=x.dtype),
                    torch.empty((tile, mid), device=x.device, dtype=torch.float8_e4m3fn),
                )
            a, pair, packed = scratch[key]
            source = x.view(rows, hidden)
            physical = triton.cdiv(rows, 16) * 16
            output = torch.empty((physical, hidden), device=x.device, dtype=x.dtype)
            for start in range(0, physical, tile):
                size = min(tile, physical - start)
                valid = min(size, rows - start)
                if hasattr(layer.gate_up, "svd_prefill"):
                    layer.gate_up.svd_prefill(source[start:start + valid], pair[:valid])
                else:
                    _encode[(triton.cdiv(size * hidden, 512),)](
                        source[start:], a.view(torch.uint8), valid * hidden, size * hidden, 512)
                    write(layer.gate_up, a[:size], pair[:size])
                down = getattr(layer, "wide_residual_down", None)
                if down is not None and valid >= down.minimum_rows:
                    output[start:start + valid].copy_(down(pair[:valid]))
                else:
                    _swiglu_encode[(size, triton.cdiv(mid, 256))](
                        pair, packed.view(torch.uint8), valid, mid, 256)
                    write(layer.down_proj, packed[:size], output[start:start + size])
            return output[:rows].view_as(x)
        return MethodType(forward, layer)

    count = 0
    for layer in model.modules():
        if (hasattr(layer, "finish_pair") and hasattr(layer.gate_up, "native_into")
                and hasattr(layer.down_proj, "native_into")):
            if hasattr(layer, "nvfp4_down") or layer.gate_up.out_features != 2 * layer.down_proj.in_features:
                raise ValueError("tiled MLP requires the native FP8 gate and down projections")
            layer.forward = wrap(layer)
            count += 1
    if not count:
        raise ValueError("no eligible FP8 MLPs")
    return dict(operator="tiled-mlp", rows=tile, bound_layers=count)
