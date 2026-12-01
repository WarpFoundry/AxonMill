"""Compare native FP8 with NVFP4 plus a calibrated BF16 subspace on real prefill inputs."""

import argparse
import json
from pathlib import Path

import torch
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4

from axonmill.compilers.nvfp4_scales import pack_fitted
from axonmill.runtime.blockscaled_matmul import Matmul
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds
from .prefill_rank import panel


def samples(body, op, panels):
    batches, ids, hashes = {}, {}, {}
    for bank in ("flat", "agent"):
        path = panels / f"search-{bank}.jsonl"
        hashes[bank] = digest(path)
        for split, records in panel(path, 12, 6).items():
            rows = []
            def collect(module, args):
                x = args[0].flatten(0, -2)
                ix = torch.linspace(0, len(x) - 1, min(len(x), 256), device=x.device).long()
                rows.append(x[ix])
            hook = op.register_forward_pre_hook(collect)
            try:
                for r in records:
                    body(input_ids=torch.tensor([r["input_ids"][:1536]], device="cuda"), use_cache=False)
            finally:
                hook.remove()
            key = bank + "/" + split
            batches[key] = torch.cat(rows)
            ids[key] = [r["id"] for r in records]
    return batches, ids, hashes


@torch.inference_mode()
def measure(run, candidate, library, index, kind, backend):
    mb = load_worker(run / "packages/base", "base").model.model.language_model
    mc = load_worker(run / "packages" / candidate, "candidate").model.model.language_model
    source, deployed = mb.layers[index], mc.layers[index]
    if kind == "gate-up":
        op = source.mlp.gate_proj
        w = torch.cat([op.weight, source.mlp.up_proj.weight]).float()
        fp8 = deployed.mlp.gate_up
    else:
        parent = "mlp" if kind == "down" else "linear_attn"
        name = "down_proj" if kind == "down" else "out_proj"
        op = getattr(getattr(source, parent), name)
        fp8 = getattr(getattr(deployed, parent), name)
        w = op.weight.float()
    banks, ids, hashes = samples(mb, op, run / "fidelity-panels")
    train = [banks[b + "/fit"].float() for b in ("flat", "agent")]
    train_y = torch.cat([(x @ w.T) / (2 * len(x)) ** 0.5 for x in train])
    torch.manual_seed(418)
    _, _, directions = torch.svd_lowrank(train_y, q=80, niter=3)
    gain = (2688 / max(x.abs().max().item() for x in train)) * w.new_ones(1)
    native = Matmul(library)
    timings = {}
    errors = {}
    controls = {}
    def report(name, fn, prepare=lambda x: x):
        errors[name], timings[name] = {}, {}
        for bank in ("flat", "agent"):
            x = banks[bank + "/check"]
            target = x.float() @ w.T
            pred = fn(prepare(x)).float()
            errors[name][bank] = ((pred - target).norm() / target.norm()).item()
        pooled = torch.cat([banks[b + "/check"] for b in ("flat", "agent")])
        for rows in (320, 1024, 1216, 4096):
            # Replay held-out activations to obtain the benchmark's physical dimensions.
            x = pooled[torch.arange(rows, device=w.device) % len(pooled)].contiguous()
            x = prepare(x)
            fn(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = fn(x)
            graph.replay()
            if not output.isfinite().all():
                raise ValueError(f"nonfinite {name} output")
            timings[name][rows] = milliseconds(graph.replay)
        print(name, errors[name], timings[name], flush=True)

    report("sealed-mxfp8", fp8)
    if kind != "gate-up":
        def encoded(x):
            rows, width = x.shape
            a = x.new_zeros(((rows + 15) // 16 * 16, width), dtype=fp8.w.dtype)
            a[:rows].copy_((x.float() * 4).clamp(-448, 448))
            return a, rows
        def native_encoded(operands):
            a, rows = operands
            return fp8.project_encoded(a, rows, (rows,), torch.bfloat16)
        report("sealed-mxfp8-with-preencoded-input", native_encoded, encoded)
        if backend == "cute-dsl":
            from .svd_model import fit
            calibrated, _ = fit(w.bfloat16(), [banks[b+"/fit"] for b in ("flat","agent")],
                                32, "residual-regression")
            report("nvfp4-fitted-rank-32",calibrated)

    for rank in (0, 32, 64):
        u = directions[:, :rank].contiguous()
        l2 = (w.T @ u).contiguous()
        residual = w - u @ l2.T if rank else w
        packed = {k: v.cuda() for k, v in pack_fitted(residual.bfloat16()).items()}
        codes, sf = packed["codes"], packed["blocks"].view(torch.uint8)
        alpha = (packed["scale"] / gain).contiguous()
        factor = alpha.item()
        l1 = (u / alpha).bfloat16().contiguous()
        l2 = l2.bfloat16()
        inv_gain = gain.reciprocal()
        u_t = u.T.bfloat16().contiguous()
        def unfused(x):
            scales, a = triton_quantize_nvfp4(x, inv_gain)
            y = x.new_empty((len(x), len(w)))
            native.project(a, codes, scales, sf, factor, w.size(1), y)
            return torch.addmm(y, x @ l2, u_t) if rank else y
        if not rank:
            report("native-nvfp4", unfused)
            continue
        if backend == "cublaslt":
            report(f"nvfp4-bf16-rank-{rank}", unfused)
            continue
        # Both paths consume exactly the same packed activation bytes and scale layout.
        from flashinfer.gemm.gemm_svdquant import mm_nvfp4_svdquant

        def fused(x):
            scales, a = triton_quantize_nvfp4(x, inv_gain)
            return mm_nvfp4_svdquant(a, codes, scales.view(torch.uint8).flatten(), sf,
                                     alpha, x @ l2, l1, backend=backend)

        x = banks["agent/check"][:320]
        ref = unfused(x).float()
        impl = fused(x).float()
        controls[rank] = ((impl - ref).norm() / ref.norm()).item()
        if not controls[rank] < .02:
            raise ValueError(f"fused and separate paths disagree at rank {rank}: {controls[rank]}")
        report(f"nvfp4-bf16-rank-{rank}", fused)
    return dict(candidate=candidate, kind=kind, layer=index, device=torch.cuda.get_device_name(),
                seed=418, backend=backend, panel_sha256=hashes, records=ids,
                gain=gain.item(), control_relative_rms=controls, relative_rms=errors, graph_ms=timings,
                weights=digest(run / "packages" / candidate / "fp8.safetensors"),
                fp4_library=digest(library), flashinfer=__import__("flashinfer").__version__,
                cuda_toolkit=str(__import__("flashinfer.jit.cpp_ext", fromlist=["get_cuda_version"]).get_cuda_version()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("candidate")
    ap.add_argument("library", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--kind", choices=["gate-up", "down", "recurrent-out"], default="gate-up")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--backend", choices=["cublaslt", "cute-dsl", "cutlass-sm120"], default="cublaslt")
    a = ap.parse_args()
    result = measure(a.run, a.candidate, a.library, a.layer, a.kind, a.backend)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
