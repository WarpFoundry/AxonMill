"""Fit a small hidden-state correction on independent episodes for a more aggressively quantized stack."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import save_file

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_rank import panel


def transforms(pairs, episode_weights=None):
    # Match the two banks and their episodes with equal weight. The identity prior
    # preserves directions poorly observed in the calibration corpus.
    width = pairs[0][0].size(-1)
    cov = torch.zeros((width, width), device="cuda")
    cross = torch.zeros_like(cov)
    if episode_weights is None:
        episode_weights = [1 / len(pairs)] * len(pairs)
    for (student, teacher), weight in zip(pairs, episode_weights, strict=True):
        x, y = student.float(), teacher.float()
        cov.addmm_(x.T, x, alpha=weight / len(x))
        cross.addmm_(x.T, y - x, alpha=weight / len(x))
    ridge = cov.diagonal().mean()
    identity = torch.eye(width, device="cuda")
    variants = {}
    for damp in (.1, 1.):
        chol = torch.linalg.cholesky(cov + damp * ridge * identity)
        # Truncating in the quadratic loss metric favors directions that
        # actually explain teacher error on the calibration rows.
        whitened = torch.linalg.solve_triangular(chol, cross, upper=False)
        u, s, vh = torch.linalg.svd(whitened, full_matrices=False)
        for rank in (32, 128):
            left = torch.linalg.solve_triangular(chol.T, u[:, :rank], upper=True)
            right = s[:rank, None] * vh[:rank]
            variants[f"ridge{damp}-rank{rank}"] = (left.contiguous(), right.contiguous())
    return variants


@torch.inference_mode()
def measure(run, recipe, export):
    start = monotonic()
    paths = {k:run / "packages" / p for k,p in (("base","base"),("candidate",recipe))}
    teacher, model = [load_worker(p,k).model for k,p in paths.items()]
    if not torch.equal(teacher.get_output_embeddings().weight, model.get_output_embeddings().weight):
        raise ValueError("hidden alignment requires the same BF16 output basis")
    def states(record):
        ids = torch.tensor([record["input_ids"][:2048]],device="cuda")
        return tuple(m.base_model(input_ids=ids,use_cache=False).last_hidden_state[0] for m in (model,teacher))
    pairs, calibration, checks, hashes = [], {}, {}, {}
    for bank in ("flat","agent"):
        source = run / "fidelity-panels" / f"search-{bank}.jsonl"
        groups = panel(source,12,12)
        hashes[bank] = digest(source)
        calibration[bank] = [r["id"] for r in groups["fit"]]
        checks[bank] = groups["check"]
        for record in groups["fit"]:
            x,y = states(record)
            positions = torch.linspace(0,len(x)-1,min(len(x),512),device=x.device).long()
            pairs.append((x[positions],y[positions]))
    variants = transforms(pairs)
    scores = {k:{} for k in ("original",*variants)}
    head = model.get_output_embeddings()
    for bank, samples in checks.items():
        for key in scores:
            scores[key][bank] = []
        for record in samples:
            x,y = states(record)
            sums = dict.fromkeys(scores, 0.)
            for i in range(0,len(x),96):
                xx,yy = x[i:i+96],y[i:i+96]
                p = teacher.get_output_embeddings()(yy).float().log_softmax(-1)
                prob = p.exp()
                ent = (prob*p).sum(dtype=torch.float64)
                for key in scores:
                    h = xx
                    if key in variants:
                        down, up = variants[key]
                        h = (xx.float() + (xx.float() @ down) @ up).to(xx.dtype)
                    q = head(h).float().log_softmax(-1)
                    sums[key] += (ent - (prob*q).sum(dtype=torch.float64)).item()
            for key,total in sums.items():
                scores[key][bank].append(dict(id=record["id"],positions=len(x),kl=total/len(x)))
        print(bank, {k:sum(row["kl"] for row in v[bank])/len(samples) for k,v in scores.items()},flush=True)
    means = {key:{b:sum(r["kl"] for r in rows)/len(rows) for b,rows in banks.items()} for key,banks in scores.items()}
    if export:
        export.mkdir(parents=True,exist_ok=True)
        for key,(down,up) in variants.items():
            save_file(dict(down=down.cpu(),up=up.cpu()),export/f"{key}.safetensors",
                      metadata=dict(parent=json.dumps(package_hashes(paths["candidate"]),sort_keys=True)))
    return dict(means=means, scores=scores, fit_ids=calibration, panel_sha256=hashes,
                packages={k:package_hashes(p) for k,p in paths.items()}, elapsed_s=monotonic()-start,
                protocol="Search only, full-vocabulary positions, BF16 output rounding after FP32 hidden correction")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("recipe")
    parser.add_argument("output",type=Path)
    parser.add_argument("--export",type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(measure(args.run,args.recipe,args.export),indent=2,allow_nan=False)+"\n")
