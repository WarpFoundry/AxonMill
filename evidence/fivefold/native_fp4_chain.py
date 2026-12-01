"""Compare native CUTLASS and CuTe compensated FP4 projection chains on deployment inputs."""

import argparse
from importlib.metadata import version
import json
import math
from statistics import median
from pathlib import Path

import torch
from flashinfer.gemm.gemm_svdquant import mm_nvfp4_svdquant, nvfp4_quantize_smooth, svdquant_linear
from flashinfer.gemm.svdquant_sm120_cutlass import get_nvfp4_svdquant_sm120_module
from flashinfer.utils import device_support_pdl
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .fp4_input_pair import capture_gates, graph_ms


def quick_ms(call):
    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    times = []
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(4):
            graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) / 4)
    return median(times)


def native_tactics(module, x, gate, reference):
    # Limit native scratch to the same practical scale as the deployed FP8 workspace.
    m, k = x.shape
    n, rank = gate.up.shape
    budget = 16 * 1024**2
    valid = {}
    for t in range(module.nvfp4_svdquant_gemm_tactic_num()):
        if module.nvfp4_svdquant_gemm_can_implement(m, n, k, rank, t):
            size = module.nvfp4_svdquant_gemm_workspace_size(m, n, k, t)
            if size <= budget:
                valid[t] = size
    if not valid:
        return dict(workspace_budget=budget, candidates=[])
    work = x.new_empty(max(1, max(valid.values())), dtype=torch.uint8)
    scales, a = triton_quantize_nvfp4(x, gate.scale)
    args = [a, gate.codes, scales.view(torch.uint8).flatten(), gate.blocks, gate.alpha, x @ gate.down, gate.up]
    output = torch.empty_like(reference)
    pdl = device_support_pdl(x.device)

    def dispatch(arguments, t):
        module.nvfp4_svdquant_gemm(*arguments, None, output, work, t, pdl)

    candidates = []
    for t, workspace in valid.items():
        ms = quick_ms(lambda: dispatch(args, t))
        rel = ((output.float() - reference.float()).norm() / reference.float().norm()).item()
        candidates.append(dict(tactic=t, product_ms=ms, workspace=workspace,
                               relative_l2=rel if math.isfinite(rel) else None))
    ranked = sorted((c for c in candidates if c["relative_l2"] is not None and c["relative_l2"] < .01),
                    key=lambda c: c["product_ms"])
    for c in ranked[:4]:
        def chain():
            s, a = triton_quantize_nvfp4(x, gate.scale)
            dispatch([a, gate.codes, s.view(torch.uint8).flatten(), gate.blocks, gate.alpha,
                      x @ gate.down, gate.up], c["tactic"])
        c["chain_ms"] = graph_ms(chain)
    return dict(workspace_budget=budget, candidates=candidates)


def benchmark(x, gate, module):
    gain = gate.scale.reciprocal()
    smooth = x.new_ones(x.size(1))
    def ordinary():
        return gate(x)
    def native_product():
        scales, a = triton_quantize_nvfp4(x, gate.scale)
        return mm_nvfp4_svdquant(a, gate.codes, scales.view(torch.uint8).flatten(), gate.blocks,
                                 gate.alpha, x @ gate.down, gate.up, backend="cutlass-sm120")
    # TorchAO encodes the first channel in the high nibble. Compare the native
    # producer bytes and move the matching permutation to the immutable weights.
    adjusted_weights = (gate.codes << 4) | (gate.codes >> 4)
    scales, codes = triton_quantize_nvfp4(x, gate.scale)
    produced, sf = nvfp4_quantize_smooth(x, smooth, gain, backend="cute-dsl")
    encoding = dict(direct_code_matches=(produced == codes).float().mean().item(),
                    swapped_code_matches=(produced == ((codes << 4) | (codes >> 4))).float().mean().item(),
                    scale_matches=(sf == scales.view(torch.uint8).flatten()).float().mean().item())
    def chain(backend, weights):
        return svdquant_linear(x, weights, gate.blocks, gate.alpha, smooth, gate.down, gate.up,
                               gain, backend=backend)
    reference = ordinary()
    methods = dict(deployed=ordinary, native_gemm=native_product,
                   native_raw=lambda: chain("cutlass-sm120", gate.codes),
                   native_repacked=lambda: chain("cutlass-sm120", adjusted_weights),
                   cute_repacked=lambda: chain("cute-dsl", adjusted_weights))
    result = {}
    for name, call in methods.items():
        actual = call()
        diff = actual.float() - reference.float()
        result[name] = dict(ms=graph_ms(call), relative_l2=(diff.norm()/reference.float().norm()).item(),
                            max_abs=diff.abs().max().item())
    return result, native_tactics(module, x, gate, reference), encoding


@torch.inference_mode()
def study(package, panel):
    native = get_nvfp4_svdquant_sm120_module()
    worker = load_worker(package, "native_chain")
    rows = [json.loads(line) for line in panel.read_text().splitlines()[:4]]
    cases = []
    for name, gate, pool in capture_gates(worker.model, rows).values():
        for m in (320, 1024, 1208, 4096):
            x = pool[torch.arange(m, device=pool.device) % len(pool)].contiguous()
            metrics, tactics, encoding = benchmark(x, gate, native)
            print(name, m, metrics, flush=True)
            cases.append(dict(layer=name, shape=[m, gate.up.size(0), x.size(1), gate.up.size(1)],
                              methods=metrics, native_tactics=tactics, encoding=encoding))
    return dict(cases=cases, package=package_hashes(package), panel_sha256=digest(panel),
                ids=[r["id"] for r in rows], device=torch.cuda.get_device_name(),
                native_tactic_count=native.nvfp4_svdquant_gemm_tactic_num(),
                versions={n:version(n) for n in ("flashinfer-python", "nvidia-cutlass-dsl", "torch")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "panel", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(study(args.package, args.panel), indent=2, allow_nan=False) + "\n")
