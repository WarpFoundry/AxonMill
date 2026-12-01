"""Bind an ahead-of-time compiled CUDA activation to compatible gated MLPs."""

import ctypes as ct
import json
from types import MethodType


import torch
from transformers.activations import ACT2FN

from .mlp_contract import plain_call, standard_mlp


class Activation:
    def __init__(self, path, sm):
        if "sm_%d%d" % torch.cuda.get_device_capability() != sm:
            raise ValueError("operator compiled for another GPU architecture")
        self.op = json.loads((path / "op.json").read_text())
        self.lib = ct.CDLL(str(path / "launch.so"))
        self.module = ct.c_void_p()
        self.fn = ct.c_void_p()
        self.lib.am_load.argtypes = [
            ct.c_char_p,
            ct.c_char_p,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(ct.c_void_p),
        ]
        rc = self.lib.am_load(
            bytes(path / "swiglu.cubin"),
            self.op["symbol"].encode(),
            ct.byref(self.module),
            ct.byref(self.fn),
        )
        if rc:
            raise RuntimeError(f"CUDA module load failed ({rc})")
        self.launch = self.lib.am_swiglu
        self.launch.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4 + [ct.c_void_p]

    def __call__(self, a, b):
        if (
            a.dtype != torch.bfloat16
            or b.dtype != a.dtype
            or a.shape != b.shape
            or not a.is_contiguous()
            or not b.is_contiguous()
        ):
            raise ValueError(
                "compiled SwiGLU requires contiguous matching BF16 tensors"
            )
        out = torch.empty_like(a)
        rc = self.launch(
            self.fn,
            a.data_ptr(),
            b.data_ptr(),
            out.data_ptr(),
            out.numel(),
            self.op["block"],
            self.op["threads"],
            self.op["shared"],
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"CUDA activation launch failed ({rc})")
        return out


def bind(model, root, stage):
    activation = Activation(root / "operators", stage["sm"])

    def forward(layer, x):
        return layer.down_proj(activation(layer.gate_proj(x), layer.up_proj(x)))

    count = 0
    for layer in model.modules():
        if (
            all(hasattr(layer, k) for k in ("up_proj", "gate_proj", "down_proj", "act_fn"))
            and type(layer.act_fn) in (torch.nn.SiLU, type(ACT2FN["silu"]))
            and plain_call(layer.act_fn)
            and standard_mlp(layer)
        ):
            layer.forward = MethodType(forward, layer)
            count += 1
    if not count:
        raise ValueError("no compatible BF16 SiLU-gated MLP")
    return {"operator": "swiglu", "compiler": stage["compiler"], "bound_layers": count}
