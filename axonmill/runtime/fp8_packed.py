"""Run aligned parallel FP8 projections as one block-scaled GEMM on SM120."""
import torch
from torch import nn

from .grouped import Group, Projection


class PackedLinear(nn.Module):
    def __init__(self, parts, ops):
        super().__init__()
        self.block = parts[0].block_size
        self.ops = ops
        self.register_buffer("weight", torch.cat([part.weight.detach() for part in parts]))
        self.register_buffer("scale", torch.cat([part.weight_scale_inv.detach().float() for part in parts]))

    def forward(self, x):
        data, scales = self.ops.act_quant(x, self.block[1])
        return self.ops.matmul(data, self.weight, scales, self.scale, self.block, x.dtype)


def bind(model):
    from transformers.integrations.finegrained_fp8 import FP8Linear, _load_finegrained_fp8_kernel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3MLP

    if model.training or model.config.model_type != 'qwen3' or torch.cuda.get_device_capability(model.device) != (12, 0):
        raise ValueError('expected an SM120 Qwen3 inference package')
    ops = _load_finegrained_fp8_kernel()
    count = 0
    for layer in model.model.layers:
        for parent, expected, names in ((layer.self_attn, Qwen3Attention, ('q_proj','k_proj','v_proj')),
                                        (layer.mlp, Qwen3MLP, ('gate_proj','up_proj'))):
            parts = [getattr(parent, name) for name in names]
            if type(parent) is not expected or any(type(p) is not FP8Linear for p in parts):
                raise ValueError('unexpected projection layout')
            for part in parts:
                if (not part.block_size or part.block_size != parts[0].block_size or part.bias is not None
                        or part.activation_scale is not None or part.out_features % part.block_size[0]
                        or part.in_features != parts[0].in_features or part.weight.dtype != torch.float8_e4m3fn
                        or part.weight_scale_inv.dtype not in (torch.float32, torch.bfloat16)):
                    raise ValueError('expected aligned, bias-free dynamic FP8 block projections')
            packed = PackedLinear(parts, ops)
            parent.packed_fp8 = packed
            group = Group(packed, [p.out_features for p in parts])
            for index, name in enumerate(names):
                setattr(parent, name, Projection(group, index))
            count += 1
    return count
