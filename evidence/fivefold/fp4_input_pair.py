"""Time fused activation packing and low-rank input projection for calibrated FP4 GEMMs."""

import argparse
import json
from pathlib import Path

import torch
import triton
from flashinfer.gemm.gemm_svdquant import mm_nvfp4_svdquant
from torchao.prototype.mx_formats.kernels import quantize_nvfp4_triton_kernel

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from axonmill.runtime.fp4_input_kernel import prepare
from .prefill_products import milliseconds



def graph_ms(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return milliseconds(graph.replay)


def bench(x, gate):
    m, k = x.shape
    n, rank = gate.up.shape
    physical = triton.cdiv(m, 128) * 128
    codes = x.new_empty((m, k // 2), dtype=torch.uint8)
    scales = x.new_zeros(physical * (k // 16), dtype=torch.uint8)
    low = x.new_empty((m, rank))
    out = x.new_empty((m, n))

    def standard():
        quantize_nvfp4_triton_kernel[(k // 64, physical // 128)](
            x, gate.scale, codes, scales.view(torch.float8_e4m3fn), *x.stride(), m, k,
            USE_TENSOR_SCALE=True, MASK_SCALES=(m != physical))
        torch.mm(x, gate.down, out=low)

    def product():
        mm_nvfp4_svdquant(codes, gate.codes, scales, gate.blocks, gate.alpha,
                          low, gate.up, out=out, backend="cute-dsl")

    def both(prepare):
        prepare()
        product()

    standard()
    product()
    ref = [a.clone() for a in (codes, scales, low, out)]
    results = []
    for bm, bk, warps in ((16, 64, 4), (16, 128, 4), (16, 256, 4), (32, 128, 4),
                          (32, 256, 8), (64, 128, 8), (64, 256, 8)):
        def fused():
            prepare(x, gate.down, gate.scale, codes, scales, low, (bm, bk, warps))
        scales.fill_(255)
        fused()
        product()
        results.append(dict(tile=[bm, bk, warps], prep_ms=graph_ms(fused),
                            product_ms=graph_ms(lambda: both(fused)),
                            unequal_code_bytes=(codes != ref[0]).sum().item(),
                            unequal_scale_bytes=(scales != ref[1]).sum().item(),
                            low_relative=((low-ref[2]).float().norm()/ref[2].float().norm()).item(),
                            output_relative=((out-ref[3]).float().norm()/ref[3].float().norm()).item()))
    return dict(standard_prep_ms=graph_ms(standard), standard_product_ms=graph_ms(lambda: both(standard)),
                trials=results)


def capture_gates(model, rows):
    mlp_name, mlp = next((n, op) for n, op in model.named_modules()
                         if hasattr(getattr(op, "gate_up", None), "svd_prefill"))
    gdn_name, gdn = next((n, op) for n, op in model.named_modules() if hasattr(op, "svd_input_pair"))
    # The bound recurrent factory retains the actual calibrated Gate as a default argument.
    recurrent, widths = gdn.svd_input_pair.__defaults__[-2:]
    if recurrent.up.size(0) != sum(widths):
        raise ValueError("incompatible recurrent input pair")
    captures = {mlp_name: [], gdn_name: []}
    def hook(name):
        def append(module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            captures[name].append(x.reshape(-1, x.size(-1)).contiguous())
        return append
    hooks = [op.register_forward_pre_hook(hook(name), with_kwargs=True)
             for name, op in ((mlp_name, mlp), (gdn_name, gdn))]
    try:
        for row in rows:
            model.base_model(input_ids=torch.tensor([row["input_ids"]], device="cuda"), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {"mlp": (mlp_name, mlp.gate_up.svd_prefill, torch.cat(captures[mlp_name])),
            "gdn": (gdn_name, recurrent, torch.cat(captures[gdn_name]))}


@torch.inference_mode()
def study(package, panel, projection):
    model = load_worker(package, "pack").model
    rows = [json.loads(line) for line in panel.read_text().splitlines()[:4]]
    name, gate, pool = capture_gates(model, rows)[projection]
    cases = {}
    for m in (301, 320, 1024, 1216, 4096):
        x = pool[torch.arange(m, device=pool.device) % len(pool)].contiguous()
        stats = cases[m] = bench(x, gate)
        chosen = min(stats["trials"], key=lambda t: t["product_ms"])
        print(m, stats["standard_product_ms"], chosen, flush=True)
    return dict(package=package_hashes(package), layer=name, device=torch.cuda.get_device_name(),
                panel_sha256=digest(panel), ids=[r["id"] for r in rows], cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("package", "panel", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--projection", choices=("mlp", "gdn"), default="mlp")
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.package, a.panel, a.projection), indent=2, allow_nan=False) + "\n")
