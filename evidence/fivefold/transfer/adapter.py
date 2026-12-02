"""Fit an independent vocabulary correction to a bound transfer recipe."""

import json

import torch
from safetensors.torch import load_file, save_file

from axonmill.runtime.family_transfer import bind

from ..head_alignment import transforms
from .fit import factor_path
from .measure import hidden


def fit_alignment(worker, work, role):
    data = json.loads((work / "inputs.json").read_text())["banks"]
    pairs = []
    for name in ("fit-flat", "fit-agent"):
        for j, row in enumerate(data[name]):
            h = hidden(worker, row["input_ids"][:1024])
            pos = torch.linspace(0, len(h) - 1, min(len(h), 96), device=h.device).long()
            teacher = torch.load(work / "teacher" / f"{name}-{j}.pt", weights_only=True)
            pairs.append((h[pos], teacher.cuda()))
    down, up = transforms(pairs)["ridge1.0-rank128"]
    save_file(
        {"down": down.cpu(), "up": up.cpu()},
        str(work / f"alignment-{role}.safetensors"),
    )
    return down, up


def apply_alignment(worker, down, up):
    worker.alignment = down, up
    head = worker.model.get_output_embeddings()
    original = head.forward

    def aligned(x):
        xf = x.float()
        return original((xf + (xf @ down) @ up).to(x.dtype))

    head.forward = aligned


def install(worker, work, role, previous, reuse_alignment=False):
    info = bind(
        worker.model,
        work / "packages/base/checkpoint",
        factor_path(work),
        role,
        previous,
    )
    if reuse_alignment:
        data = load_file(str(work / f"alignment-{role}.safetensors"), device="cuda")
        down, up = data["down"], data["up"]
    else:
        print("Calibrating vocabulary alignment", flush=True)
        down, up = fit_alignment(worker, work, role)
    apply_alignment(worker, down, up)
    return info
