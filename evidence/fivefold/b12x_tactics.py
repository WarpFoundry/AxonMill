"""Time valid SM120 MXFP8 tiles at the deployed projection scales and shapes."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import torch
from flashinfer.gemm.gemm_mm_mxfp8_cute_dsl import _b12x_gemm_mxfp8_runner, _B12X_MM_MXFP8_KERNEL_CACHE

from axonmill.package import package_hashes
from .exact_bank import load_worker
from .prefill_products import milliseconds


def timed(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return milliseconds(graph.replay)


@torch.inference_mode()
def measure(package):
    worker = load_worker(package, "candidate")
    layer = worker.model.model.language_model.layers[0]
    ops = {"gate_up": layer.mlp.gate_up, "down": layer.mlp.down_proj,
           "qkv": layer.linear_attn.in_proj_qkv, "out": layer.linear_attn.out_proj}
    rng = torch.Generator(device="cuda").manual_seed(924)
    runner = _b12x_gemm_mxfp8_runner(12, 0, False, torch.bfloat16)
    results = {}
    for name, op in ops.items():
        n, k = op.w.shape
        alpha = (op.s * op.x_scale).flatten().contiguous()
        for m in (320, 1024, 1216, 4096):
            x = torch.randn((m, k), device="cuda", generator=rng).to(op.w.dtype)
            sm, sn, sk = (m+127)//128, (n+127)//128, (k+127)//128
            sx = x.new_full((sm*sk*512,), 127, dtype=torch.uint8)
            sw = x.new_full((sn*sk*512,), 127, dtype=torch.uint8)
            out = x.new_empty((m, n), dtype=torch.bfloat16)
            if not op.native_into(x, out):
                raise ValueError("shape missed the deployed cuBLASLt path")
            reference = out.float()
            control = timed(lambda: op.native_into(x, out))
            inputs = [x, op.w.T, sx, sw, None, out, None]
            trials = {}
            for tactic in runner.get_valid_tactics(inputs, None):
                # The upstream MXFP8 convenience entry sets alpha to one. Its compiled
                # GEMM accepts a device scalar; reuse the same compiled tile for real scales.
                runner.forward(inputs, tactic=tactic)
                key = (32, *tactic, False, torch.bfloat16)
                compiled, _ = _B12X_MM_MXFP8_KERNEL_CACHE[(x.device.index, key)]
                def launch():
                    compiled(x, op.w, out, sm, sn, sk, sx.data_ptr(), sw.data_ptr(), alpha)
                elapsed = timed(launch)
                error = ((out.float() - reference).norm() / reference.norm()).item()
                if not error < .01:
                    raise ValueError(f"scaled tile disagrees with deployed GEMM: {tactic}, {error}")
                tile, _, swap, prefetch, _, _ = tactic
                label = f"{tile[0]}x{tile[1]}/swap={int(swap)}/prefetch={int(prefetch)}"
                trials[label] = dict(ms=elapsed, relative_rms=error)
            best = min(trials, key=lambda t:trials[t]["ms"])
            results[f"{name}/{m}"] = dict(native_ms=control, alpha=alpha.item(), trials=trials, best=best,
                                            speedup=control/trials[best]["ms"])
            print(name, m, best, results[f"{name}/{m}"]["speedup"], flush=True)
    return dict(cases=results, package=package_hashes(package), device=torch.cuda.get_device_name(), seed=924,
                versions={k:version(k) for k in ("flashinfer-python", "nvidia-cutlass-dsl", "torch")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(measure(args.package), indent=2, allow_nan=False) + "\n")
