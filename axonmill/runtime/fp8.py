"""FP8 tensor-core prefill and a BF16-activation, FP8-weight GEMV decode path."""

from types import MethodType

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
def _swiglu_encode(Pair, Encoded, rows, width: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    valid = (row < rows) & (col < width)
    offset = row * (2 * width) + col
    gate = tl.load(Pair + offset, valid, 0).to(tl.float32)
    up = tl.load(Pair + offset + width, valid, 0).to(tl.float32)
    activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    product = (activated * up).to(tl.bfloat16).to(tl.float32)
    code = tl.maximum(-448.0, tl.minimum(448.0, product * 4.0)).to(tl.float8e4nv)
    tl.store(Encoded + row * width + col, code.to(tl.uint8, bitcast=True), col < width)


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
        self.register_buffer("decode_weight", None)
        if decode == "bf16-cache":
            # Small GEMMs run directly on the values represented by the FP8 package.
            # The expanded matrix is resident on the device for the life of this worker.
            self.decode_weight = (w.float() * s).to(torch.bfloat16)
        self.register_buffer("decode_input", None)
        if decode == "fp8-graph-mm":
            self.decode_input = torch.zeros((16, w.shape[1]), dtype=w.dtype, device=w.device)
        self.in_features = w.shape[1]
        self.out_features = w.shape[0]

    def forward(self, x):
        k = self.in_features
        rows = x.numel() // k
        if self.decode_weight is not None and rows <= 16:
            return nn.functional.linear(x, self.decode_weight)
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
        if self.decode_input is not None and rows <= 16:
            # Each row is independent. The single-session worker reuses this
            # fixed address inside captured GEMMs for all short-row shapes.
            a = self.decode_input
            a[:rows].copy_((x.reshape(rows, k) * 4).clamp(-448, 448))
        else:
            padded = triton.cdiv(rows, 16) * 16
            a = torch.empty((padded, k), dtype=self.w.dtype, device=x.device)
            _encode[(triton.cdiv(a.numel(), 512),)](
                x.contiguous(), a.view(torch.uint8), rows * k, a.numel(), 512
            )
        return self.project_encoded(a, rows, x.shape[:-1], x.dtype)

    def project_encoded(self, a, rows, prefix, dtype):
        y = torch._scaled_mm(
            a,
            self.w.T,
            scale_a=self.x_scale,
            scale_b=self.s,
            out_dtype=dtype,
            use_fast_accum=True,
        )
        return y[:rows].view(*prefix, self.out_features)


def bind(model, root, stage):
    weights = load_file(str(root / "fp8.safetensors"), device="cuda")
    fused = set()
    if stage.get("fuse_gate_up"):
        from .mlp_contract import plain_call, standard_mlp

        def from_pair(layer, pair):
            rows = pair.numel() // pair.shape[-1]
            if stage.get("fuse_swiglu_encode") and rows > 16:
                if hasattr(layer, "nvfp4_down") and rows >= layer.nvfp4_down.minimum_rows:
                    return layer.nvfp4_down(pair)
                down = layer.down_proj
                width = down.in_features
                padded = triton.cdiv(rows, 16) * 16
                encoded = torch.empty((padded, width), device=pair.device, dtype=down.w.dtype)
                tile, warps = 256, 4
                if stage.get("tune_tiles") and width == 3584 and rows >= 512:
                    tile, warps = (2048, 4) if rows < 2048 else (512, 8)
                _swiglu_encode[(padded, triton.cdiv(width, tile))](
                    pair, encoded.view(torch.uint8), rows, width, tile, num_warps=warps
                )
                return down.project_encoded(encoded, rows, pair.shape[:-1], pair.dtype)
            gate, up = pair.chunk(2, dim=-1)
            return layer.down_proj(layer.act_fn(gate) * up)

        def forward(layer, hidden):
            return from_pair(layer, layer.gate_up(hidden))

        for gate in stage["names"]:
            if not gate.endswith(".mlp.gate_proj.weight"):
                continue
            parent = gate.removesuffix(".gate_proj.weight")
            layer = model.get_submodule(parent)
            up = parent + ".up_proj.weight"
            pair = (layer.gate_proj, layer.up_proj)
            if not standard_mlp(layer) or any(
                type(p) is not nn.Linear or p.bias is not None or not plain_call(p)
                for p in pair
            ):
                raise ValueError(f"unsupported packed FP8 MLP at {parent}")
            if stage.get("fuse_swiglu_encode"):
                from transformers.activations import ACT2FN

                if (
                    type(layer.act_fn) not in (nn.SiLU, type(ACT2FN["silu"]))
                    or not plain_call(layer.act_fn)
                    or parent + ".down_proj.weight" not in stage["names"]
                ):
                    raise ValueError("fused FP8 activation requires SiLU and a packed down projection")
            if not torch.equal(weights[gate + ".scale"], weights[up + ".scale"]):
                raise ValueError("FP8 gate and up must share one pack scale")
            codes = torch.cat((weights[gate + ".codes"], weights[up + ".codes"]))
            layer.gate_up = FP8Linear(codes, weights[gate + ".scale"], stage["decode"])
            del layer.gate_proj, layer.up_proj
            layer.forward = MethodType(forward, layer)
            if stage.get("fuse_swiglu_encode"):
                layer.finish_pair = MethodType(from_pair, layer)
            fused.update((gate, up))

    for key in stage["names"]:
        if key in fused:
            continue
        path = key.removesuffix(".weight")
        layer = model.get_submodule(path)
        codes = weights[key + ".codes"]
        if (
            type(layer) is not nn.Linear
            or layer.bias is not None
            or layer.weight.shape != codes.shape
        ):
            raise ValueError(
                f"FP8 requires an unmodified bias-free projection of the packed shape: {path}"
            )
        model.set_submodule(
            path,
            FP8Linear(codes, weights[key + ".scale"], stage["decode"]),
        )
    return {
        "operator": "fp8",
        "decode": stage["decode"],
        "packed_linears": len(stage["names"]),
        "fused_pairs": len(fused) // 2,
    }
