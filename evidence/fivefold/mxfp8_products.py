"""Compare scalar FP8 and native MXFP8 GEMM on the same E4M3 operand bytes."""

import argparse
import ctypes as C
import json
from pathlib import Path

import torch
import triton

from axonmill.plugins.nvfp4_overlay import build_library
from axonmill.runtime.blockscaled_matmul import Matmul
from axonmill.source import digest
from .prefill_products import milliseconds


def measure(backend, rows, n, k, generator):
    device = "cuda"
    def operand(shape):
        return torch.randn(shape, generator=generator, device=device).to(torch.float8_e4m3fn)
    x, w = operand((rows, k)), operand((n, k))
    scale = torch.ones(1, device=device)
    def scalar():
        return torch._scaled_mm(x, w.T, scale, scale, out_dtype=torch.bfloat16, use_fast_accum=True)

    def ones(rows):
        # Uniform UE8M0 scales make all swizzled entries equal to exponent bias.
        return torch.full((triton.cdiv(rows, 128) * 128 * triton.cdiv(k // 32, 4) * 4,),
                          127, dtype=torch.uint8, device=device)
    a, b = ones(rows), ones(n)
    out = torch.empty((rows, n), device=device, dtype=torch.bfloat16)
    plan = C.c_void_p()
    size = backend.scratch.numel()
    rc = backend.lib.create_plan(backend.handle, rows, n, k, a.data_ptr(), b.data_ptr(), size, C.byref(plan))
    if rc:
        return dict(rows=rows, n=n, k=k, plan_status=rc)
    stream = torch.cuda.current_stream().cuda_stream
    def native():
        rc = backend.lib.run_plan(backend.handle, plan, x.data_ptr(), w.data_ptr(), a.data_ptr(),
                                  b.data_ptr(), 1.0, out.data_ptr(), backend.scratch.data_ptr(), size, stream)
        if rc:
            raise RuntimeError(f"cuBLASLt MXFP8 returned {rc}")
    try:
        native()
        ref = scalar().float()
        rel_l2 = ((out.float() - ref).norm() / ref.norm()).item()
        return dict(rows=rows, n=n, k=k, plan_status=0, relative_l2=rel_l2,
                    scalar_ms=milliseconds(scalar), mxfp8_ms=milliseconds(native))
    finally:
        backend.lib.release_plan(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "panels", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    build_library(args.output, mxfp8=True)
    backend = Matmul(args.output / "libmxfp8_matmul.so")
    cfg = json.loads(args.config.read_text())
    cfg = cfg.get("text_config", cfg)
    hidden, mid = cfg["hidden_size"], cfg["intermediate_size"]
    rng = torch.Generator(device="cuda").manual_seed(61)
    results, panels = {}, {}
    for group in ("short", "long"):
        path = args.panels / f"confirm-{group}.jsonl"
        panels[group] = digest(path)
        lengths = [len(json.loads(line)["input_ids"]) for line in path.read_text().splitlines()]
        for batch in (1, 4):
            rows = triton.cdiv(batch * max(lengths[:batch]), 16) * 16
            for name, n, k in (("gate-up", 2 * mid, hidden), ("down", hidden, mid)):
                results[f"{group}/b{batch}/{name}"] = measure(backend, rows, n, k, rng)
    (args.output / "results.json").write_text(json.dumps(dict(
        device=torch.cuda.get_device_name(), torch=torch.__version__, panels=panels, results=results
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
