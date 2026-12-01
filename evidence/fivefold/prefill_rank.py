"""Measure the held-out output error of activation-weighted low-rank prefill projections."""

import argparse
import json
from pathlib import Path

import torch

from axonmill.runtime.model import load_class
from axonmill.source import digest


def panel(path, fit, check):
    rows, groups = [], set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        group = row.get("episode_id") or row["id"]
        if group not in groups:
            groups.add(group)
            rows.append(row)
        if len(rows) == fit + check:
            return {"fit": rows[:fit], "check": rows[fit:]}
    raise ValueError(f"insufficient independent episodes in {path}")


@torch.inference_mode()
def study(package, root, indices, samples, checks, maximum):
    source = json.loads((package / "source.json").read_text())
    model = load_class(package, source).from_pretrained(
        package / "checkpoint", dtype="auto", local_files_only=True).eval().to("cuda")
    body = model.model.language_model
    matrices, modules = {}, {}
    for index in indices:
        layer = body.layers[index]
        families = {"mlp": (layer.mlp.gate_proj, layer.mlp.up_proj)}
        if hasattr(layer, "linear_attn"):
            families["qkv-z"] = (layer.linear_attn.in_proj_qkv, layer.linear_attn.in_proj_z)
        for kind, group in families.items():
            key = f"layers.{index}/{kind}"
            modules[key] = group[0]
            matrices[key] = torch.cat([op.weight for op in group]).float()

    observations = {}
    token_counts, ids, hashes = {}, {}, {}
    for bank in ("flat", "agent"):
        path = root / f"search-{bank}.jsonl"
        hashes[bank] = digest(path)
        for split, rows in panel(path, samples, checks).items():
            subset = f"{bank}/{split}"
            moments = {k: w.new_zeros(w.size(1), w.size(1)) for k, w in matrices.items()}

            def collector(name):
                def accumulate(module, inputs):
                    x = inputs[0].flatten(0, -2).float()
                    moments[name].addmm_(x.T, x)
                return accumulate

            handles = [op.register_forward_pre_hook(collector(k)) for k, op in modules.items()]
            try:
                tokens = [r["input_ids"][:maximum] for r in rows]
                for row in tokens:
                    body(input_ids=torch.tensor([row], device="cuda"), use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
            token_counts[subset] = sum(map(len, tokens))
            ids[subset] = [r["id"] for r in rows]
            observations[subset] = {k: h / token_counts[subset] for k, h in moments.items()}

    results = {}
    for name, w in matrices.items():
        width = w.size(1)
        covariance = (observations["flat/fit"][name] + observations["agent/fit"][name]) / 2
        energy = w.T @ w
        ridge = covariance.diag().mean() * 1e-5
        chol = torch.linalg.cholesky(covariance + ridge * torch.eye(width, device=w.device))
        whitened = chol.T @ energy @ chol
        _, vectors = torch.linalg.eigh((whitened + whitened.T) / 2)
        ranks = {}
        for rank in (128, 256, 384, 512, 768):
            if rank >= width:
                continue
            basis = vectors[:, -rank:]
            right = torch.linalg.solve_triangular(chol.T, basis, upper=True).T
            left = (w @ chol) @ basis
            residual = w - left @ right
            loss = residual.T @ residual
            errors = {}
            for bank in ("flat", "agent"):
                h = observations[f"{bank}/check"][name]
                errors[bank] = ((loss * h).sum().clamp_min(0) / (energy * h).sum()).sqrt().item()
            ranks[rank] = dict(relative_output_rms=errors,
                               fraction_dense_macs=rank * (width + w.size(0)) / w.numel())
        results[name] = ranks
        print(name, {r: round(v["relative_output_rms"]["agent"], 3) for r, v in ranks.items()}, flush=True)
    return dict(source=source, device=torch.cuda.get_device_name(), panel_sha256=hashes, ids=ids,
                tokens=token_counts, max_prefix=maximum, covariance_ridge=1e-5,
                metric="held-out relative projection RMS in FP32 with original BF16 weights and inputs",
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "panels", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 9, 21])
    parser.add_argument("--fit", type=int, default=12)
    parser.add_argument("--check", type=int, default=6)
    parser.add_argument("--max-prefix", type=int, default=1536)
    args = parser.parse_args()
    result = study(args.package, args.panels, args.layers, args.fit, args.check, args.max_prefix)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
