"""Packed NVFP4 weights and live NVFP4 activations for block-scaled CUDA GEMM."""

from importlib.metadata import version

import torch
from safetensors.torch import load_file
from torch import nn
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4


def pack(weight):
    if (
        weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or any(n % 64 for n in weight.shape)
    ):
        raise ValueError(
            "NVFP4 requires a BF16 matrix with both dimensions divisible by 64"
        )
    weight = weight.cuda().contiguous()
    scale = (weight.abs().amax().float() / (6 * 448)).clamp_min(1e-12).reshape(1)
    blocks, codes = triton_quantize_nvfp4(weight, scale)
    return {
        "codes": codes.cpu(),
        "blocks": blocks.flatten().cpu(),
        "scale": scale.cpu(),
    }


class NVFP4Linear(nn.Module):
    def __init__(self, codes, blocks, scale, bias=None, cache_decode=False):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("blocks", blocks)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.register_buffer("decode_weight", None)
        if cache_decode:
            from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

            logical = NVFP4Tensor(
                codes, blocks, 16, torch.bfloat16, scale, None, is_swizzled_scales=True
            )
            self.decode_weight = logical.to_dtype(torch.bfloat16).contiguous()

    def forward(self, hidden):
        rows = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        if self.decode_weight is not None and len(rows) <= 16:
            return nn.functional.linear(hidden, self.decode_weight, self.bias)
        # Both operands use matching nibble order and swizzled E4M3 block scales.
        blocks, codes = triton_quantize_nvfp4(rows)
        fp4 = torch.float4_e2m1fn_x2
        output = torch._scaled_mm(
            codes.view(fp4),
            self.codes.view(fp4).T,
            blocks.flatten(),
            self.blocks,
            out_dtype=torch.bfloat16,
        )
        output = (output * self.scale).to(hidden.dtype)
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*hidden.shape[:-1], self.codes.shape[0])


def bind(model, root, stage):
    if torch.cuda.get_device_capability()[0] not in (10, 12):
        raise ValueError("NVFP4 recipe requires a supported Blackwell GPU")
    if stage["torchao"] != version("torchao"):
        raise ValueError(
            "NVFP4 package and worker must agree on the torchao packing format"
        )
    packed = load_file(str(root / "nvfp4.safetensors"), device="cuda")
    for name in stage["names"]:
        path = name.removesuffix(".weight")
        layer = model.get_submodule(path)
        codes = packed[name + ".codes"]
        if not isinstance(layer, nn.Linear) or (
            layer.out_features,
            layer.in_features,
        ) != (codes.shape[0], 2 * codes.shape[1]):
            raise ValueError(f"incompatible packed projection {name}")
        model.set_submodule(
            path,
            NVFP4Linear(
                codes,
                packed[name + ".blocks"],
                packed[name + ".scale"],
                layer.bias,
                cache_decode=stage.get("decode") == "bf16-cache",
            ),
        )
    return {
        "operator": "nvfp4-scaled-mm",
        "layers": len(stage["names"]),
        "block_size": 16,
    }
