"""Compare native cuBLASLt and FlashInfer SM120 MXFP8 on the same encoded products."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from flashinfer import mm_mxfp8
from flashinfer.jit.cpp_ext import get_cuda_version
from safetensors import safe_open

from axonmill.runtime.blockscaled_matmul import Matmul
from axonmill.source import digest
from .prefill_products import milliseconds


@torch.inference_mode()
def measure(package):
    weights = package / "fp8.safetensors"
    with safe_open(weights, framework="pt") as f:
        def codes(name):
            return f.get_tensor("model.language_model.layers.0." + name + ".weight.codes").cuda()
        projections = dict(gate_up=torch.cat([codes("mlp.gate_proj"), codes("mlp.up_proj")]),
                           down=codes("mlp.down_proj"), qkv=codes("linear_attn.in_proj_qkv"),
                           out=codes("linear_attn.out_proj"))
    native = Matmul(package / "libmxfp8_matmul.so")
    rng = torch.Generator(device="cuda").manual_seed(7240)
    results = {}
    for name, w in projections.items():
        n, k = w.shape
        for m in (320, 1024, 1216, 4096):
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=rng).to(w.dtype)
            def scales(rows):
                return torch.full((((rows + 127) // 128) * 128 * (k // 32),), 127, dtype=torch.uint8, device="cuda")
            sx, sw = scales(m), scales(n)
            y = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            runs = dict(cublaslt=lambda: native.project(x, w, sx, sw, 1., k, y),
                        b12x=lambda: mm_mxfp8(x, w.T, sx, sw, out=y, backend="b12x"))
            receipts = {}
            expected = None
            for backend, run in runs.items():
                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run()
                graph.replay()
                value = y.float()
                if not value.isfinite().all():
                    raise ValueError("nonfinite matmul output")
                if expected is None:
                    expected = value
                receipts[backend] = dict(ms=milliseconds(graph.replay),
                                          relative_rms=((value - expected).norm() / expected.norm()).item())
            results[f"{name}/{m}"] = receipts
            print(name, m, receipts, flush=True)
    return dict(device=torch.cuda.get_device_name(), cuda_toolkit=str(get_cuda_version()), torch=torch.__version__,
                flashinfer=version("flashinfer-python"), cutlass_dsl=version("nvidia-cutlass-dsl"),
                method="Pre-encoded operands, identical scales, unit alpha, allocated BF16 output in graph replay",
                fp8_sha256=digest(weights), seed=7240, results=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("package", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    a.output.write_text(json.dumps(measure(a.package), indent=2, allow_nan=False) + "\n")
