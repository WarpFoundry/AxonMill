"""Benchmark a fused BF16 DeltaNet gate projection and both gate nonlinearities."""

import argparse
import json
from pathlib import Path

import torch
import triton

from axonmill.runtime.prefill_gates import _project
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds
from .svd_projection import samples


@torch.inference_mode()
def measure(run):
    pack = run / "packages/base"
    body = load_worker(pack, "base").model.model.language_model
    layer = next(l.linear_attn for l in body.layers if hasattr(l, "linear_attn"))
    banks, ids, hashes = samples(body, layer.in_proj_a, run / "fidelity-panels")
    pool = torch.cat([banks[b + "/check"] for b in ("flat", "agent")])
    first, second = layer.in_proj_a.weight, layer.in_proj_b.weight
    heads, width = first.shape
    if first.shape != second.shape or heads != 16 or width % 128:
        raise ValueError("gate microbenchmark requires 16 heads and width divisible by 128")
    pair = torch.stack([first, second], 1).reshape(-1, width).contiguous()
    decay = -layer.A_log.float().exp()
    bias = layer.dt_bias.float()
    results = {}
    for m in (297, 320, 1024, 1216, 4096):
        x = pool[torch.arange(m, device=pool.device) % len(pool)].contiguous()
        beta, g = [torch.empty((m, heads), device=x.device, dtype=torch.float32) for _ in range(2)]
        def ordinary():
            return (layer.in_proj_b(x).sigmoid().float(),
                    -layer.A_log.float().exp() * torch.nn.functional.softplus(layer.in_proj_a(x).float() + layer.dt_bias))
        reference = ordinary()
        def captured(fn):
            fn()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
            return milliseconds(graph.replay)
        control = captured(ordinary)
        trials = {}
        for bm, bk, warps in ((16, 32, 4), (16, 64, 4), (16, 128, 4),
                              (32, 32, 4), (32, 64, 4), (32, 128, 4), (64, 64, 4), (64, 128, 8)):
            def fused():
                _project[(triton.cdiv(m, bm),)](x, pair, decay, bias, beta, g, m, width, heads, bm, bk,
                                              num_warps=warps, enable_fp_fusion=False)
            elapsed = captured(fused)
            diff = [(a-b).abs() for a,b in zip((beta, g), reference, strict=True)]
            if any(not v.isfinite().all() for v in diff):
                raise ValueError("nonfinite gate output")
            trials[f"{bm}/{bk}/{warps}"] = dict(ms=elapsed, max_abs=[v.max().item() for v in diff],
                                               relative_rms=[(v.norm()/r.norm()).item() for v,r in zip(diff, reference, strict=True)])
        results[m] = dict(original_ms=control, trials=trials)
        print(m, control, min(v["ms"] for v in trials.values()), flush=True)
    return dict(results=results, layer=layer.layer_idx, source=digest(pack / "source.json"),
                panels=hashes, records=ids, device=torch.cuda.get_device_name())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(measure(args.run), indent=2, allow_nan=False) + "\n")
