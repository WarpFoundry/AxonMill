"""Fit the two prefill projection families to the target checkpoint and calibration episodes."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from axonmill.family_transfer import checkpoint_plan, projection_plan
from axonmill.source import digest

from ..svd_model import fit


def identity(work):
    source = json.loads((work / "inputs-identity.json").read_text())
    checkpoint = work / "packages/base/checkpoint"
    actual = {p.name: digest(p) for p in checkpoint.glob("*.safetensors")}
    if actual != source["weights"] or digest(work / "inputs.json") != source["inputs"]:
        raise ValueError(
            "checkpoint weights or rendered inputs changed since panel preparation"
        )
    return {
        "inputs": digest(work / "inputs-identity.json"),
        "config": digest(work / "packages/base/checkpoint/config.json"),
        "calibration": [
            digest(work / "teacher" / f"projections-fit-{name}.pt")
            for name in ("flat", "agent")
        ],
        "method": "residual-regression-rank32-v1",
    }


def factor_path(work):
    root = Path((work / "factor-directory").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["identity"] != identity(work):
        raise ValueError("factors belong to another checkpoint or calibration panel")
    for name, expected in manifest["files"].items():
        if digest(root / name) != expected:
            raise ValueError(f"fitted projection checksum mismatch: {name}")
    return root


@torch.inference_mode()
def prepare(work, dest=None):
    torch.manual_seed(418)
    root = work / "packages/base/checkpoint"
    plan, index = checkpoint_plan(root)
    ref = work / "factor-directory"
    if ref.exists() and Path(ref.read_text()).is_dir():
        existing = factor_path(work)
        if dest is not None and dest.resolve() != existing.resolve():
            raise ValueError("workspace already points to a different fitted set")
        return
    if dest is None:
        dest = Path(tempfile.mkdtemp(prefix="axonmill-transfer-factors-"))
    else:
        dest = dest.resolve()
        dest.mkdir(parents=True, exist_ok=False)
    banks = [
        torch.load(work / "teacher" / f"projections-fit-{name}.pt", weights_only=True)
        for name in ("flat", "agent")
    ]
    for key, names in projection_plan(plan).items():
        path = dest / (key + ".safetensors")
        weights = []
        for name in names:
            with safe_open(root / index[name], framework="pt") as f:
                weights.append(f.get_tensor(name).cuda())
        weight = torch.cat(weights)
        del weights
        # The regression solves a damped covariance in float32.
        _, factors = fit(
            weight, [b[key].cuda() for b in banks], 32, "residual-regression"
        )
        save_file(
            {k: t.cpu().contiguous() for k, t in factors.items()},
            str(path.with_suffix(".part")),
        )
        path.with_suffix(".part").replace(path)
        del _, factors, weight
        print(key, flush=True)

    manifest = {
        "identity": identity(work),
        "files": {p.name: digest(p) for p in sorted(dest.glob("*.safetensors"))},
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    ref.write_text(str(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument(
        "--dest", type=Path, help="New directory for persistent calibration artifacts"
    )
    args = p.parse_args()
    prepare(args.work, args.dest)
