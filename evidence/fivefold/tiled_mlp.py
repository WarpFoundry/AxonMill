"""Time a complete native block-scaled MLP using reusable, capacity-limited scratch."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch
import triton

from axonmill.runtime.blockscaled_matmul import Matmul
from axonmill.runtime.fp8 import _swiglu_encode
from axonmill.source import digest
from .prefill_products import milliseconds


@torch.inference_mode()
def measure(package, output):
    weights = package / "fp8.safetensors"
    prefix = "model.language_model.layers.0.mlp."
    with safe_open(weights, framework="pt") as f:
        def tensor(proj, field):
            return f.get_tensor(prefix + proj + "_proj.weight." + field).cuda()
        gate, up, down = [tensor(n, "codes") for n in ("gate", "up", "down")]
        fg, fu, fd = [tensor(n, "scale").item() * .25 for n in ("gate", "up", "down")]
    if fg != fu:
        raise ValueError("expected a common scale for gate and up")
    pair_w = torch.cat((gate, up))
    mid, hidden = gate.shape
    native = Matmul(package / "libmxfp8_matmul.so")
    scales = torch.full((max(8192, 2 * mid) * max(mid, hidden) // 32,), 127,
                        dtype=torch.uint8, device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(1802)
    results = {}
    for rows in (1024, 1208, 4096):
        physical = triton.cdiv(rows, 16) * 16
        a = (4 * torch.randn((physical, hidden), dtype=torch.bfloat16, device="cuda",
                             generator=rng)).to(gate.dtype)
        a[rows:].zero_()
        variants = {}
        baseline = None
        for tile in dict.fromkeys((physical, 1024, 768, 512, 256)):
            if tile > physical:
                continue
            pair = torch.empty((tile, 2 * mid), device="cuda", dtype=torch.bfloat16)
            packed = torch.empty((tile, mid), device="cuda", dtype=gate.dtype)
            value = torch.empty((physical, hidden), device="cuda", dtype=torch.bfloat16)
            def run():
                for start in range(0, physical, tile):
                    stop = min(start + tile, physical)
                    count = stop - start
                    native.project(a[start:stop], pair_w, scales, scales, fg, hidden, pair[:count])
                    _swiglu_encode[(count, triton.cdiv(mid, 256))](
                        pair, packed.view(torch.uint8), min(count, rows - start), mid, 256)
                    native.project(packed[:count], down, scales, scales, fd, mid, value[start:stop])
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            graph.replay()
            result = value[:rows].float()
            if baseline is None:
                baseline = result.clone()
            variants[tile] = dict(
                graph_ms=milliseconds(graph.replay), eager_ms=milliseconds(run),
                temporary_bytes=pair.nbytes + packed.nbytes,
                relative_rms=((result - baseline).norm() / baseline.norm()).item(),
                max_absolute=(result - baseline).abs().max().item(),
            )
        results[rows] = variants
        print(rows, {k: round(v["graph_ms"], 4) for k, v in variants.items()}, flush=True)
    output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), fp8_sha256=digest(weights),
                                      seed=1802, layer=0, rows=results), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.package, args.output)
