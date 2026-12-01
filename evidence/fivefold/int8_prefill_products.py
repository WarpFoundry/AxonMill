"""Compare row-scaled INT8 and deployed FP8 products on seeded BF16 inputs."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from axonmill.runtime.fp8 import FP8Linear
from axonmill.runtime.mxfp8 import bind
from axonmill.source import digest
from .prefill_products import milliseconds


@triton.jit
def _quant(X, Q, Scale, Rows, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, Block)
    x = tl.load(X + row * Width + col, (row < Rows) & (col < Width), 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1e-12) / 127.0
    tl.store(Scale + row, scale)
    tl.store(Q + row * Width + col, libdevice.rint(x / scale).to(tl.int8), col < Width)


@triton.jit
def _output(Acc, Xs, Ws, Y, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    acc = tl.load(Acc + row * Width + col, col < Width, 0).to(tl.float32)
    values = acc * tl.load(Ws + col, col < Width, 0) * tl.load(Xs + row)
    tl.store(Y + row * Width + col, values, col < Width)


def measure(weight, layer, generator, rows, quant_weight, quant_scale):
    outputs, inputs = weight.shape
    x = torch.randn(rows, inputs, dtype=torch.bfloat16, device="cuda", generator=generator)
    padded = triton.cdiv(rows, 16) * 16
    codes = torch.empty(padded, inputs, device=x.device, dtype=torch.int8)
    scales = quant_scale.new_empty(padded)
    result = x.new_empty(rows, outputs)

    def int8():
        _quant[(padded,)](x, codes, scales, rows, inputs, triton.next_power_of_2(inputs))
        products = torch._int_mm(codes, quant_weight)
        _output[(rows, triton.cdiv(outputs, 256))](products, scales, quant_scale, result, outputs, 256)
        return result

    reference = torch.nn.functional.linear(x, weight).float()

    def relative(value):
        return ((value.float() - reference).norm() / reference.norm()).item()

    return dict(fp8_ms=milliseconds(lambda: layer(x)), fp8_l2=relative(layer(x)),
                int8_ms=milliseconds(int8), int8_l2=relative(int8()))


@torch.inference_mode()
def compare(reference, package, output):
    generator = torch.Generator(device="cuda").manual_seed(204)
    packed = package / "fp8.safetensors"
    model, = (reference / "checkpoint").glob("*.safetensors")
    scores = {}
    groups = (("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",), ("linear_attn.in_proj_qkv",))
    with safe_open(model, framework="pt") as src, safe_open(packed, framework="pt") as fp8:
        for names in groups:
            keys = ["model.language_model.layers.0." + name + ".weight" for name in names]
            weight = torch.cat([src.get_tensor(k) for k in keys]).cuda()
            codes = torch.cat([fp8.get_tensor(k + ".codes") for k in keys]).cuda()
            scales = [fp8.get_tensor(k + ".scale") for k in keys]
            if not all(torch.equal(scale, scales[0]) for scale in scales):
                raise ValueError("combined FP8 projection requires shared weight scale")
            layer = FP8Linear(codes, scales[0].cuda(), "gemv")
            bind(torch.nn.ModuleList([layer]), package, dict(minimum_rows=512, maximum_rows=8192))
            quant_scale = weight.float().abs().amax(1).clamp_min(1e-12) / 127
            quant_weight = (weight.float() / quant_scale[:, None]).round().clamp(-127, 127).to(torch.int8).T
            for rows in (297, 1024, 1208, 4096):
                key = f"{'+'.join(names)}/{rows}x{weight.size(0)}x{weight.size(1)}"
                scores[key] = measure(weight, layer, generator, rows, quant_weight, quant_scale)
                print(key, scores[key], flush=True)
    output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                                      weights_sha256=digest(model), fp8_sha256=digest(packed),
                                      reference="BF16 weights and synthetic BF16 activations",
                                      seed=204, scores=scores), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "package", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.reference, args.package, args.output)
