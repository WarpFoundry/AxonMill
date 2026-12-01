"""Sweep SM120 compensated four-bit GEMM tiles on real MLP and recurrent projections."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import torch
from flashinfer.gemm.gemm_svdquant import _sm120_nvfp4_svdquant_runner, mm_nvfp4_svdquant
from flashinfer.utils import device_support_pdl
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .fp4_input_pair import capture_gates, graph_ms


def packed_inputs(layer, x):
    scales, codes = triton_quantize_nvfp4(x, layer.scale)
    out = x.new_empty((len(x), layer.up.size(0)))
    return [codes, layer.codes, scales.view(torch.uint8).flatten(), layer.blocks,
            layer.alpha.flatten()[:1], x @ layer.down, layer.up, None, out]


def sweep(gate, x):
    args = packed_inputs(gate, x)
    out = args[-1]
    def standard():
        mm_nvfp4_svdquant(*args[:7], out=out, backend="cute-dsl")
    standard()
    reference = out.clone()
    runner = _sm120_nvfp4_svdquant_runner(device_support_pdl(x.device))
    rows = []
    for tactic in runner.get_valid_tactics(args, None):
        def call():
            return runner(inputs=args, tactic=tactic)
        ms = graph_ms(call)
        diff = out.float() - reference.float()
        rows.append(dict(tile=tactic, ms=ms, relative_rms=(diff.norm()/reference.float().norm()).item(),
                         max_abs=diff.abs().max().item()))
    return dict(standard_ms=graph_ms(standard), trials=rows)


@torch.inference_mode()
def measure(package, panel, row_counts):
    model = load_worker(package, "tactics").model
    rows = [json.loads(line) for line in panel.read_text().splitlines()[:4]]
    operands = capture_gates(model, rows)
    cases = []
    for name, gate, pool in operands.values():
        for m in row_counts:
            x = pool[torch.arange(m, device=pool.device) % len(pool)].contiguous()
            stats = sweep(gate, x)
            cases.append(dict(layer=name, shape=[m, gate.up.size(0), x.size(1), gate.up.size(1)], **stats))
            win = min(stats["trials"], key=lambda t: t["ms"])
            print(name, m, stats["standard_ms"]/win["ms"], win, flush=True)
    return dict(package=package_hashes(package), panel_sha256=digest(panel), ids=[r["id"] for r in rows],
                device=torch.cuda.get_device_name(), versions={n:version(n) for n in
                ("flashinfer-python", "nvidia-cutlass-dsl", "torch")}, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("package", "panel", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[320, 1024, 1208, 1232, 4096])
    a = p.parse_args()
    a.output.write_text(json.dumps(measure(a.package, a.panel, a.rows), indent=2, allow_nan=False) + "\n")
