"""Time prequantized GEMMs and complete activation-to-output paths on fixed panel shapes."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4

from axonmill.runtime.fp8 import FP8Linear
from axonmill.runtime.nvfp4 import NVFP4Linear, pack
from axonmill.source import digest


def milliseconds(fn):
    for _ in range(3):
        fn()
    timings = []
    for _ in range(7):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            fn()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) / 10)
    return median(timings)


@torch.inference_mode()
def measure(rows, outputs, inputs, rng):
    x = torch.randn((rows, inputs), generator=rng, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((outputs, inputs), generator=rng, device="cuda").bfloat16() * 0.02
    scale = (weight.abs().amax().float() / 448).reshape(1)
    fp8 = FP8Linear((weight.float() / scale).to(torch.float8_e4m3fn), scale, "gemv")
    compressed = {name: value.cuda() for name, value in pack(weight).items()}
    fp4 = NVFP4Linear(**compressed)
    padded = triton.cdiv(rows, 16) * 16
    a8 = torch.zeros((padded, inputs), dtype=fp8.w.dtype, device="cuda")
    a8[:rows].copy_((x.float() * 4).clamp(-448, 448))
    block, codes = triton_quantize_nvfp4(x)
    packed_type = torch.float4_e2m1fn_x2

    def prequantized_fp4():
        return torch._scaled_mm(
            codes.view(packed_type), fp4.codes.view(packed_type).T, block.flatten(), fp4.blocks,
            out_dtype=torch.bfloat16,
        )

    eager = lambda: torch.nn.functional.linear(x, weight)
    reference = eager().float()
    return dict(
        shape=[rows, outputs, inputs],
        bf16_ms=milliseconds(eager),
        fp8_gemm_ms=milliseconds(lambda: fp8.project_encoded(a8, rows, (rows,), x.dtype)),
        fp8_full_ms=milliseconds(lambda: fp8(x)),
        nvfp4_gemm_ms=milliseconds(prequantized_fp4),
        nvfp4_full_ms=milliseconds(lambda: fp4(x)),
        relative_l2={
            name: ((projection(x).float() - reference).norm() / reference.norm()).item()
            for name, projection in (("fp8", fp8), ("nvfp4", fp4))
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "panels", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    cfg = cfg.get("text_config", cfg)
    hidden, mid = cfg["hidden_size"], cfg["intermediate_size"]
    rng = torch.Generator(device="cuda").manual_seed(43)
    results, hashes = {}, {}
    for panel in ("short", "long"):
        path = args.panels / f"confirm-{panel}.jsonl"
        hashes[panel] = digest(path)
        lengths = [len(json.loads(line)["input_ids"]) for line in path.read_text().splitlines()]
        for batch, rows in ((1, lengths[0]), (4, 4 * max(lengths[:4]))):
            for name, n, k in (("gate-up", 2 * mid, hidden), ("down", hidden, mid)):
                results[f"{panel}/b{batch}/{name}"] = measure(rows, n, k, rng)
    args.output.write_text(json.dumps(dict(
        device=torch.cuda.get_device_name(), torch=torch.__version__, seed=43,
        description="Warm synthetic MLP products on actual panel dimensions",
        panels=hashes, results=results,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
