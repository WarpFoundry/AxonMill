"""Share activation quantization and W4A8 matvec across same-input projection groups."""

from types import MethodType

import torch

from .int8_decode import Projection


def group(layers, wide=None):
    projections = [layer.forward for layer in layers]
    if not all(isinstance(p, Projection) and p.weight.dtype == torch.uint8 and p.width == projections[0].width
               for p in projections):
        raise ValueError("grouped decode requires compatible W4A8 projections")
    first = projections[0]
    widths = [p.weight.size(0) for p in projections]
    weight = torch.cat([p.weight for p in projections])
    scales = torch.cat([p.scales for p in projections])
    for p, w, s in zip(projections, weight.split(widths), scales.split(widths)):
        p.weight, p.scales = w, s

    def run(x, *, output=None):
        rows = x.numel() // first.width
        if wide is not None and rows > 16 and x.dtype == torch.bfloat16:
            return wide.parts(x)
        if rows not in (1, 4) or x.dtype != torch.bfloat16:
            return tuple(layer(x) for layer in layers)
        x = x.contiguous()
        out = output if output is not None else x.new_empty((*x.shape[:-1], weight.size(0)))
        rc = first.project(x.data_ptr(), weight.data_ptr(), scales.data_ptr(), first.scratch.data_ptr(),
                           first.x_scales.data_ptr(), out.data_ptr(), rows, first.width,
                           weight.size(0), torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"grouped W4A8 projection failed with CUDA status {rc}")
        return out.split(widths, -1)
    return run


def bind(model, root, stage):
    count = 0
    for layer in model.modules():
        if type(layer).__name__ == stage["attention"]:
            current = layer.forward.__func__
            scope = dict(current.__globals__)
            exec(compile((root / "grouped_attention_forward.py").read_text(),
                         str(root / "grouped_attention_forward.py"), "exec"), scope)
            layer.grouped_decode_inputs = group([layer.q_proj, layer.k_proj, layer.v_proj], getattr(layer, "joint_prefill", None))
            layer.forward = MethodType(scope["forward"], layer)
        elif (hasattr(layer, "qkv_prefill") and hasattr(layer, "in_proj_qkv")
              and hasattr(layer, "in_proj_z")):
            layer.grouped_decode_inputs = group([layer.in_proj_qkv, layer.in_proj_z])
        else:
            continue
        count += 1
    if not count:
        raise ValueError("no compatible attention projections")
    return dict(operator="grouped-w4a8-decode", bound_layers=count)
