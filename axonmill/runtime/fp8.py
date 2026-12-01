"""FP8 tensor-core prefill and a BF16-activation, FP8-weight GEMV decode path."""

import torch
from torch import nn
import triton
import triton.language as tl
from safetensors.torch import load_file


@triton.jit
def _encode(X, Y, n, total, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < n, 0).to(tl.float32)
    encoded = tl.maximum(-448.0, tl.minimum(448.0, 4.0 * x)).to(tl.float8e4nv)
    tl.store(Y + i, encoded.to(tl.uint8, bitcast=True), i < total)


@triton.jit
def _gemv(
    X, W, S, Y, N: tl.constexpr, K: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, BK)
    x = tl.load(X + cols, cols < K, 0).to(tl.float32)
    w = (
        tl.load(
            W + rows[:, None] * K + cols[None, :],
            (rows[:, None] < N) & (cols[None, :] < K),
            0,
        )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    result = tl.sum(w * x[None, :], 1) * tl.load(S)
    tl.store(Y + rows, result, rows < N)


class FP8Linear(nn.Module):
    def __init__(self, w, s, decode):
        super().__init__()
        self.register_buffer("w", w)
        self.register_buffer("s", s)
        self.register_buffer("x_scale", torch.tensor(0.25, device=w.device))
        self.decode = decode
        self.in_features = w.shape[1]
        self.out_features = w.shape[0]

    def forward(self, x):
        k = self.in_features
        rows = x.numel() // k
        if rows == 1 and self.decode == "gemv":
            out = torch.empty(
                (*x.shape[:-1], self.out_features), dtype=x.dtype, device=x.device
            )
            _gemv[(triton.cdiv(self.out_features, 8),)](
                x,
                self.w.view(torch.uint8),
                self.s,
                out,
                self.out_features,
                k,
                8,
                triton.next_power_of_2(k),
            )
            return out
        padded = triton.cdiv(rows, 16) * 16
        a = torch.empty((padded, k), dtype=self.w.dtype, device=x.device)
        _encode[(triton.cdiv(a.numel(), 512),)](
            x.contiguous(), a.view(torch.uint8), rows * k, a.numel(), 512
        )
        y = torch._scaled_mm(
            a,
            self.w.T,
            scale_a=self.x_scale,
            scale_b=self.s,
            out_dtype=x.dtype,
            use_fast_accum=True,
        )
        return y[:rows].view(*x.shape[:-1], self.out_features)


def bind(model, root, stage):
    weights = load_file(str(root / "fp8.safetensors"), device="cuda")
    for key in stage["names"]:
        path = key.removesuffix(".weight")
        model.set_submodule(
            path,
            FP8Linear(
                weights[key + ".codes"], weights[key + ".scale"], stage["decode"]
            ),
        )
    return {
        "operator": "fp8",
        "decode": stage["decode"],
        "packed_linears": len(stage["names"]),
    }
