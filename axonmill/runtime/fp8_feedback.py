"""Install fitted prefill codes in place after the decode operators have packed their weights."""

from safetensors import safe_open
import torch


@torch.no_grad()
def bind(model, root, stage):
    with safe_open(root / "fp8_feedback.safetensors", framework="pt", device="cpu") as fitted:
        for name in stage["names"]:
            op = model.get_submodule(name)
            codes = fitted.get_tensor(name + ".weight.codes")
            if (not hasattr(op, "native_into") or op.w.dtype != torch.float8_e4m3fn
                    or codes.dtype != op.w.dtype or codes.shape != op.w.shape):
                raise ValueError(f"incompatible deployed FP8 projection: {name}")
            op.w.copy_(codes)
    return dict(operator="calibrated-fp8-prefill", projections=len(stage["names"]))
