"""Measure an FP8 gate/up GEMM that emits the down projection's encoded input."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch
import triton
import triton.language as tl

from axonmill.runtime.fp8 import FP8Linear, _swiglu_encode
from axonmill.runtime.mxfp8 import bind
from axonmill.source import digest
from .prefill_products import milliseconds


@triton.jit
def _product(A, W, Out, Alpha, Rows, Inputs: tl.constexpr, Mid: tl.constexpr,
             M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BlockScaled: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    out_col = tl.program_id(1) * N + tl.arange(0, N)
    inner = tl.arange(0, K)
    acc = tl.full((M, N), 0, tl.float32)
    for i in range(Inputs // K):
        k = i * K + inner
        a = tl.load(A + row[:, None] * Inputs + k[None, :], row[:, None] < Rows, 0).to(tl.float8e4nv, bitcast=True)
        w = tl.load(W + out_col[:, None] * Inputs + k[None, :], out_col[:, None] < 2 * Mid, 0).to(tl.float8e4nv, bitcast=True)
        if BlockScaled:
            ones_a = tl.full((M, K // 32), 127, tl.uint8)
            ones_w = tl.full((N, K // 32), 127, tl.uint8)
            acc = tl.dot_scaled(a, ones_a, "e4m3", tl.trans(w), ones_w, "e4m3", acc)
        else:
            acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.float32)
    pair = (acc * Alpha).to(tl.bfloat16).to(tl.float32)
    gate, up = pair.reshape(M, N // 2, 2).split()
    activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    product = (activated * up).to(tl.bfloat16).to(tl.float32)
    code = tl.clamp(product * 4, -448., 448.).to(tl.float8e4nv)
    col = tl.program_id(1) * (N // 2) + tl.arange(0, N // 2)
    tl.store(Out + row[:, None] * Mid + col[None, :], code.to(tl.uint8, bitcast=True),
             (row[:, None] < Rows) & (col[None, :] < Mid))


@torch.inference_mode()
def measure(package, output, block_scaled):
    rng = torch.Generator(device="cuda").manual_seed(438)
    weights = package / "fp8.safetensors"
    prefix = "model.language_model.layers.0.mlp."
    with safe_open(weights, framework="pt") as f:
        gate, up = [f.get_tensor(prefix + n + "_proj.weight.codes").cuda() for n in ("gate", "up")]
        s, other = [f.get_tensor(prefix + n + "_proj.weight.scale") for n in ("gate", "up")]
    if not torch.equal(s, other):
        raise ValueError("the source gate and up projections must share a scale")
    mid, inputs = gate.shape
    layer = FP8Linear(torch.cat((gate, up)), s.cuda(), "gemv")
    bind(torch.nn.ModuleList([layer]), package, dict(minimum_rows=512, maximum_rows=8192))
    interleaved = torch.stack((gate.view(torch.uint8), up.view(torch.uint8)), 1)
    interleaved = interleaved.flatten(0, 1).view(gate.dtype)
    cases = {}
    for rows in (297, 1024, 1208, 4096):
        physical = triton.cdiv(rows, 16) * 16
        x = torch.randn(physical, inputs, dtype=torch.bfloat16, device="cuda", generator=rng)
        a = (x * 4).to(gate.dtype)
        a[rows:].zero_()
        y = torch.empty(physical, mid, dtype=gate.dtype, device="cuda")
        def current():
            pair = layer.project_encoded(a, rows, (rows,), torch.bfloat16)
            _swiglu_encode[(physical, triton.cdiv(mid, 256))](pair, y.view(torch.uint8), rows, mid, 256)
        current()
        expected = y.float()
        timings = {}
        for m, n, k, warps in ((32, 128, 64, 4), (64, 128, 64, 4), (64, 128, 128, 4),
                               (64, 256, 64, 8), (128, 128, 64, 8), (128, 256, 128, 8)):
            def fused():
                return _product[(triton.cdiv(physical, m), triton.cdiv(2 * mid, n))](
                    a.view(torch.uint8), interleaved.view(torch.uint8), y.view(torch.uint8), float_alpha, physical, inputs, mid, m, n, k, block_scaled,
                    num_warps=warps, num_stages=3)
            float_alpha = s.item() * 0.25
            kernel = fused()
            actual = y.float()
            timings[f"{m}x{n}x{k}/{warps}"] = dict(ms=milliseconds(fused),
                relative_l2=((actual - expected).norm() / expected.norm()).item(),
                identical_fraction=(actual == expected).float().mean().item(),
                native_block_scale="block_scale" in kernel.asm["ptx"],
                spills=kernel.n_spills)
        cases[rows] = dict(current_ms=milliseconds(current), fused=timings)
        print(rows, cases[rows], flush=True)
    output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), seed=438,
                                      fp8_sha256=digest(weights), block_scaled=block_scaled,
                                      cases=cases), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--block-scaled", action="store_true")
    args = parser.parse_args()
    measure(args.package, args.output, args.block_scaled)
