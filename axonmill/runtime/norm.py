"""Triton lowering for the affine output of unit-offset RMS normalization."""

from types import MethodType
import torch
import triton
import triton.language as tl


@triton.jit
def _affine(X, Inv, Gain, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + i, i < N, 0).to(tl.float32)
    gain = tl.load(Gain + i, i < N, 0)
    inv = tl.load(Inv + row)
    tl.store(Out + row * N + i, (x * inv) * gain, i < N)


def bind(model, root, stage):
    count = 0
    for layer in model.modules():
        if type(layer).__name__ != "Qwen3_5RMSNorm":
            continue
        gain = (1.0 + layer.weight.detach().float()).contiguous()

        def forward(self, x, gain=gain):
            # Retain the framework's reduction order and reciprocal sqrt semantics.
            inv = torch.rsqrt(x.float().pow(2).mean(-1) + self.eps).contiguous()
            x = x.contiguous()
            y = torch.empty_like(x)
            width = x.shape[-1]
            _affine[(x.numel() // width,)](
                x,
                inv,
                gain,
                y,
                width,
                triton.next_power_of_2(width),
                enable_fp_fusion=False,
            )
            return y

        layer.forward = MethodType(forward, layer)
        count += 1
    if not count:
        raise ValueError("no unit-offset Qwen RMSNorm matched")
    return {"operator": "rms-affine", "backend": "triton", "bound_layers": count}
