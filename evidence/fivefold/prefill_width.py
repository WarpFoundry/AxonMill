"""Measure calibrated MLP channel reductions during prefill on the existing full-depth package."""

import argparse
import importlib
import json
from pathlib import Path
from time import monotonic

import torch
import triton
from safetensors.torch import save_file

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_rank import panel
from .prefill_products import milliseconds


def fit(codes, scale, banks, cuts):
    # Minimize the deployed projection's squared error after removing channels.
    # Estimate equal-weight per-bank covariance in the encoded SwiGLU domain.
    h = sum(x.float().T @ x.float() * (.5 / len(x)) for x in banks)
    h.diagonal().add_(.05 * h.diagonal().mean())
    inv_diag = torch.cholesky_inverse(torch.linalg.cholesky(h)).diagonal()
    w = codes.float() * scale
    cost = w.square().sum(0) / inv_diag
    order = cost.argsort(stable=True)
    fits = {}
    for cut in cuts:
        removed, keep = order[:cut], order[cut:].sort().values
        chol = torch.linalg.cholesky(h[keep][:, keep])
        lost = w[:, removed] @ h[removed][:, keep]
        adjustment = torch.cholesky_solve(lost.T.contiguous(), chol).T
        fitted = ((w[:,keep] + adjustment) / scale).clamp(-448,448).to(codes.dtype)
        fits[cut] = (keep, fitted.contiguous())
    return fits


def get_rows(body, layers, groups):
    samples = {n: [] for n in layers}
    def wrap(name, project):
        def recording(a, rows, prefix, dtype):
            idx = torch.linspace(0, rows-1, min(256, rows), device=a.device).long()
            samples[name].append(a.view(torch.uint8)[idx].view(a.dtype).to(torch.bfloat16).cpu() * .25)
            return project(a, rows, prefix, dtype)
        return recording
    originals = {name: mlp.down_proj.project_encoded for name, mlp in layers.items()}
    try:
        for name, mlp in layers.items():
            mlp.down_proj.project_encoded = wrap(name, originals[name])
        for row in groups:
            body(input_ids=torch.tensor([row["input_ids"][:1536]], device="cuda"), use_cache=False)
    finally:
        for name, method in originals.items():
            layers[name].down_proj.project_encoded = method
    if any(len(v) != len(groups) for v in samples.values()):
        raise ValueError("incomplete capture of real post-SwiGLU activations")
    return {k:torch.cat(v) for k,v in samples.items()}


class CompactMLP:
    def __init__(self, layer, keep, fitted, encode):
        gate, down = layer.gate_up, layer.down_proj
        self.width = len(keep)
        pair = gate.w.view(torch.uint8)[torch.cat((keep, keep + down.in_features))].view(gate.w.dtype)
        self.gate = type(gate)(pair, gate.s, "gemv")
        self.down = type(down)(fitted, down.s, "gemv")
        self.encode = encode

    def __call__(self, x):
        rows = x.numel() // self.gate.in_features
        physical = triton.cdiv(rows,16)*16
        pair = self.gate(x)
        packed = x.new_empty((physical,self.width), dtype=self.down.w.dtype)
        self.encode[(physical,triton.cdiv(self.width,256))](pair, packed.view(torch.uint8), rows,self.width,256)
        return self.down.project_encoded(packed, rows, x.shape[:-1], x.dtype)


@torch.inference_mode()
def measure(run, recipe, cuts, export):
    start = monotonic()
    paths = {"base":run/"packages/base", "candidate":run/"packages"/recipe}
    teacher, model = (load_worker(path, role).model for role,path in paths.items())
    layers = {k:v for k,v in model.named_modules() if k.endswith(".mlp")
              and hasattr(v,"gate_up") and not hasattr(v.gate_up,"svd_prefill")}
    fp8 = importlib.import_module(next(iter(layers.values())).gate_up.__module__)
    native = importlib.import_module(fp8.__package__+".mxfp8")
    data, hashes, xs, fit_ids = {}, {}, {}, {}
    for bank in ("flat","agent"):
        path = run/"fidelity-panels"/f"search-{bank}.jsonl"
        samples = panel(path, 12, 12)
        hashes[bank] = digest(path)
        fit_ids[bank] = [r["id"] for r in samples["fit"]]
        data[bank] = samples["check"]
        xs[bank] = get_rows(model.base_model,layers,samples["fit"])
    variants = {str(c):{} for c in cuts}
    middle = cuts[len(cuts)//2]
    mask_only = f"{middle}-unfitted"
    variants[mask_only] = {}
    blobs = {k:{} for k in cuts} if export else {}
    candidates = torch.nn.ModuleList()
    kept_names = {}
    for name, mlp in layers.items():
        down = mlp.down_proj
        fits = fit(down.w, down.s, [xs[b].pop(name).cuda() for b in data], cuts)
        for cut,(keep,fitted) in fits.items():
            if export:
                blobs[cut][name+".keep"] = keep.cpu()
                blobs[cut][name+".down"] = fitted.cpu()
            compact = CompactMLP(mlp,keep,fitted,fp8._swiglu_encode)
            variants[str(cut)][name] = compact
            candidates.extend((compact.gate,compact.down))
            if cut == middle:
                stock = down.w.view(torch.uint8)[:,keep].contiguous().view(down.w.dtype)
                plain = CompactMLP(mlp,keep,stock,fp8._swiglu_encode)
                candidates.extend((plain.gate,plain.down))
                variants[mask_only][name] = plain
        kept_names[name] = down.in_features
    native.bind(candidates, paths["candidate"],dict(minimum_rows=512,direct_minimum_rows=192,maximum_rows=32768))
    first = next(iter(layers))
    timing = {}
    def capture(fn, x):
        fn(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn(x)
        return milliseconds(graph.replay)
    torch.manual_seed(769)
    for rows in (320,1024,1216,4096):
        x = torch.randn((1,rows,layers[first].gate_up.in_features),device="cuda",dtype=torch.bfloat16)
        timing[rows] = {"original":capture(layers[first],x)}
        for cut in cuts:
            timing[rows][str(cut)] = capture(variants[str(cut)][first],x)
    originals = {name:mlp.forward for name,mlp in layers.items()}
    scores = {}
    for kind in ["original",*variants]:
        for name, mlp in layers.items():
            mlp.forward = originals[name] if kind=="original" else variants[kind][name]
        scores[kind] = {}
        for bank, samples in data.items():
            records = []
            for row in samples:
                ids = torch.tensor([row["input_ids"][:2048]],device="cuda")
                hs = [m.base_model(input_ids=ids,use_cache=False).last_hidden_state[0] for m in (teacher,model)]
                total = 0.
                for i in range(0,ids.size(1),96):
                    p,q = (m.get_output_embeddings()(h[i:i+96]).float().log_softmax(-1)
                           for m,h in zip((teacher,model),hs,strict=True))
                    total += (p.exp()*(p-q)).sum(dtype=torch.float64).item()
                records.append(dict(id=row["id"],positions=ids.size(1),kl=total/ids.size(1)))
            scores[kind][bank] = dict(mean=sum(r["kl"] for r in records)/len(records),rows=records)
        print(kind, {k:v["mean"] for k,v in scores[kind].items()}, flush=True)
    if export:
        export.mkdir(parents=True,exist_ok=True)
        parent = package_hashes(paths["candidate"])
        for cut in cuts:
            save_file(blobs[cut],export/f"width-{cut}.safetensors",
                      metadata={"parent":json.dumps(parent,sort_keys=True),"cut":str(cut)})
    return dict(packages={k:package_hashes(p) for k,p in paths.items()}, eligible_layers=kept_names, fit_ids=fit_ids,
                panel_sha256=hashes, cuts=cuts, scores=scores, layer_timing_ms=timing, timed_layer=first,
                device=torch.cuda.get_device_name(), seconds=monotonic()-start,
                protocol="Full-vocabulary uncached deployed model, independent fit/check search episodes, first 2048 real positions")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("recipe")
    p.add_argument("output",type=Path)
    p.add_argument("--cuts",nargs="+",type=int,default=[128,256,512])
    p.add_argument("--export",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(measure(a.run,a.recipe,a.cuts,a.export),indent=2,allow_nan=False)+"\n")
