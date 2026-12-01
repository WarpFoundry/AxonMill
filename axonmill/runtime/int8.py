"""Row-wise weight and token-wise activation quantization using CUDA integer GEMM."""

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file


class Int8Linear(nn.Module):
    def __init__(self, codes, scale):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)

    def forward(self, x):
        flat = x.flatten(0, -2).float()
        scale = flat.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        codes = (flat / scale).round().clamp(-127, 127).to(torch.int8)
        rows = len(codes)
        padded = max(32, ((rows + 15) // 16) * 16)
        if padded != rows:
            codes = F.pad(codes, (0, 0, 0, padded - rows))
        y = torch._int_mm(codes, self.codes.T)[:rows].float() * scale * self.scale
        return y.to(x.dtype).view(*x.shape[:-1], -1)


def bind(model, root, stage):
    weights = load_file(str(root / "int8.safetensors"), device="cuda")
    for key in stage["names"]:
        path = key.removesuffix(".weight")
        previous = model.get_submodule(path)
        if not isinstance(previous, nn.Linear) or previous.bias is not None:
            raise TypeError(f"unsupported linear module {path}")
        model.set_submodule(
            path, Int8Linear(weights[key + ".codes"], weights[key + ".scale"])
        )
    return {"kind": "w8a8", "linear_layers": len(stage["names"])}
