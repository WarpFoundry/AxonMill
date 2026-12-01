"""Fit native FP8 output weights on teacher activations, then score deployed prefill logits."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_rank import panel


def fit_codes(weight, scale, samples):
    width = weight.size(1)
    cov = weight.new_zeros((width, width), dtype=torch.float32)
    cross = torch.zeros_like(cov)
    for batch in samples:
        x = batch.float()
        q = (x * 4).clamp(-448, 448).to(torch.float8_e4m3fn).float() * 0.25
        cov.addmm_(q.T, q, alpha=0.5 / len(x))
        cross.addmm_(q.T, x - q, alpha=0.5 / len(x))
    cov.diagonal().add_(0.1 * cov.diagonal().mean())
    chol = torch.linalg.cholesky(cov)
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(chol), upper=True)
    w = weight.float()
    drift = (w @ torch.cholesky_solve(cross, chol).T)
    variants = {}
    for name, compensation in (("weight", 0), ("both", 1)):
        work = w + compensation * drift
        packed = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
        for start in range(0, width, 16):
            stop = min(width, start + 16)
            block = work[:, start:stop].contiguous()
            codes = (block / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            packed[:, start:stop] = codes
            if stop < width:
                errors = torch.linalg.solve_triangular(inverse[start:stop, start:stop].T,
                                                       (block - codes.float() * scale).T.contiguous(), upper=False)
                work[:, stop:].addmm_(errors.T, inverse[start:stop, stop:], alpha=-1)
        variants[name] = packed.cpu()
    return variants


@torch.inference_mode()
def measure(run, recipe, export, scope="outputs"):
    start = monotonic()
    paths = {"base": run / "packages/base", "candidate": run / "packages" / recipe}
    base, optimized = (load_worker(path, role).model for role, path in paths.items())
    projections = {}
    suffixes = ((".mlp.down_proj", ".linear_attn.out_proj", ".self_attn.o_proj") if scope == "outputs"
                else (".linear_attn.in_proj_qkv", ".linear_attn.in_proj_z", ".self_attn.q_proj",
                      ".self_attn.k_proj", ".self_attn.v_proj"))
    for name, module in base.named_modules():
        if name.endswith(suffixes):
            if scope == "attention-input" and hasattr(optimized.get_submodule(name.rsplit(".", 1)[0]), "svd_input_pair"):
                continue
            op = optimized.get_submodule(name)
            if not hasattr(op, "w") or op.w.dtype != torch.float8_e4m3fn or module.weight.shape != op.w.shape:
                raise ValueError(f"incompatible FP8 output projection at {name}")
            projections[name] = (module, op)
    if not projections:
        raise ValueError("missing eligible FP8 output projections")

    xs, checks, fit_ids, hashes = {}, {}, {}, {}
    for bank in ("flat", "agent"):
        path = run / "fidelity-panels" / f"search-{bank}.jsonl"
        hashes[bank] = digest(path)
        samples = panel(path, 12, 12)
        checks[bank] = samples["check"]
        fit_ids[bank] = [r["id"] for r in samples["fit"]]
        activations = {name: [] for name in projections}
        def hook(name):
            def capture(module, args):
                rows = args[0].flatten(0, -2)
                ix = torch.linspace(0, len(rows) - 1, min(256, len(rows)), device=rows.device).long()
                activations[name].append(rows[ix].cpu())
            return capture
        handles = [module.register_forward_pre_hook(hook(name)) for name, (module, _) in projections.items()]
        try:
            for row in samples["fit"]:
                base.base_model(input_ids=torch.tensor([row["input_ids"][:1536]], device="cuda"), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        if any(len(v) != len(samples["fit"]) for v in activations.values()):
            raise ValueError("a fitted projection did not receive all calibration inputs")
        xs[bank] = {name: torch.cat(v) for name, v in activations.items()}

    replacements = {name: fit_codes(module.weight, op.s, [xs[b].pop(name).cuda() for b in checks])
                    for name, (module, op) in projections.items()}
    scores = {}
    for method in ("original", "weight", "both"):
        if method != "original":
            for name, (_, op) in projections.items():
                op.w.copy_(replacements[name][method])
        scores[method] = {}
        for bank, rows in checks.items():
            records = []
            for row in rows:
                ids = torch.tensor([row["input_ids"][:2048]], device="cuda")
                states = [m.base_model(input_ids=ids, use_cache=False).last_hidden_state[0] for m in (base, optimized)]
                total = 0.
                for i in range(0, ids.size(1), 96):
                    p, q = (m.get_output_embeddings()(h[i:i+96]).float().log_softmax(-1)
                            for m, h in zip((base, optimized), states, strict=True))
                    total += (p.exp() * (p - q)).sum(dtype=torch.float64).item()
                records.append(dict(id=row["id"], positions=ids.size(1), kl=total / ids.size(1)))
            scores[method][bank] = dict(mean=sum(r["kl"] for r in records)/len(records), rows=records)
        print(method, {b:v["mean"] for b,v in scores[method].items()}, flush=True)
    if export:
        from safetensors.torch import load_file, save_file
        best = min(scores, key=lambda m: max(v["mean"] for v in scores[m].values()))
        if best != "original":
            updated = {name + ".weight.codes": methods[best] for name, methods in replacements.items()}
            # Preserve any disjoint output calibration that was active in the measured control.
            prior = paths["candidate"] / "fp8_feedback.safetensors"
            inherited = load_file(prior) if prior.exists() else {}
            if updated.keys() & inherited.keys():
                raise ValueError("feedback sweep overlaps a previously fitted projection")
            save_file(inherited | updated, export,
                      metadata={"source": digest(paths["candidate"]/"source.json"),
                                "parent_fp8": digest(paths["candidate"]/"fp8.safetensors"), "method": best,
                                "scope": scope, "inherited": digest(prior) if inherited else ""})
    return dict(packages={k:package_hashes(p) for k,p in paths.items()}, inputs=hashes, fit_ids=fit_ids,
                scope=scope, projections=list(projections), scores=scores, seconds=monotonic()-start,
                method="Native FP8 projections with frozen scales; equal-weight banks; 16-column covariance compensation, damping 0.1",
                device=torch.cuda.get_device_name())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("recipe")
    p.add_argument("output", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--scope", choices=("outputs", "attention-input"), default="outputs")
    args = p.parse_args()
    args.output.write_text(json.dumps(measure(args.run, args.recipe, args.export, args.scope), indent=2, allow_nan=False)+"\n")
