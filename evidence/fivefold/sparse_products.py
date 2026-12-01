"""Measure 2:4 E4M3 prefill against the retained dense MXFP8 kernel on this GPU."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from axonmill.runtime.blockscaled_matmul import Matmul
from axonmill.source import digest
from .prefill_products import milliseconds


def captured(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return milliseconds(graph.replay)


@torch.inference_mode()
def measure(package):
    file = package / "fp8.safetensors"
    with safe_open(file, framework="pt") as f:
        def weight(name):
            return f.get_tensor("model.language_model.layers.0." + name + ".weight.codes").cuda()
        matrices = dict(gate_up=torch.cat([weight("mlp.gate_proj"), weight("mlp.up_proj")]),
                        down=weight("mlp.down_proj"), qkv=weight("linear_attn.in_proj_qkv"),
                        out=weight("linear_attn.out_proj"))
    mm = Matmul(package / "libmxfp8_matmul.so")
    rng = torch.Generator(device="cuda").manual_seed(671)
    results = {}
    for name, dense in matrices.items():
        n, k = dense.shape
        groups = dense.float().view(n, k // 4, 4)
        kept = groups.abs().topk(2, dim=-1).indices
        sparse = torch.zeros_like(groups).scatter_(-1, kept, groups.gather(-1, kept)).view(n, k).to(dense.dtype)
        compressed = torch._cslt_compress(sparse)
        for m in (320, 1024, 1216, 4096):
            x = torch.randn(m, k, device="cuda", generator=rng).to(dense.dtype)
            sx = torch.full(((m + 127) // 128 * 128 * (k // 32),), 127, device="cuda", dtype=torch.uint8)
            sw = torch.full(((n + 127) // 128 * 128 * (k // 32),), 127, device="cuda", dtype=torch.uint8)
            dst = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
            native_ms = captured(lambda: mm.project(x, dense, sx, sw, 1., k, dst))
            best = torch._cslt_sparse_mm_search(compressed, x.T, out_dtype=dst.dtype, transpose_result=True)
            def product():
                return torch._cslt_sparse_mm(compressed, x.T, out_dtype=dst.dtype, transpose_result=True, alg_id=best)
            ms = captured(product)
            act = product().float()
            mm.project(x, sparse, sx, sw, 1., k, dst)
            error = ((dst.float() - act).norm() / act.norm()).item()
            if error > .01 or not torch.isfinite(act).all():
                raise ValueError(f"compressed GEMM output mismatch: {error}")
            results[f"{name}/{m}"] = dict(native_ms=native_ms, sparse_ms=ms, dense_over_sparse=native_ms / ms,
                algorithm=best, relative_l2_on_same_weights=error)
            print(name, m, results[f"{name}/{m}"], flush=True)
    return dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cusparselt=torch.backends.cusparselt.version(),
                seed=671, weights_sha256=digest(file), cases=results,
                method="CUDA graph replay with pre-encoded unit-scale E4M3 operands and BF16 output; sparse weights compressed offline")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(measure(args.package), indent=2, allow_nan=False) + "\n")
