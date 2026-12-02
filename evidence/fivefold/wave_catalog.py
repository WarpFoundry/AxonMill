"""Build a folded projection recipe with a head fitted to matching quantized weights."""

import argparse
import json
from pathlib import Path

from axonmill.package import package_hashes
from axonmill.source import digest
from .folded_catalog import extend


def build(spec, parent, package, student, tactics, fit, factors):
    result = json.loads(fit.read_text())
    weights = result["packages"]["student"]
    if package_hashes(student) != weights:
        raise ValueError("the student package differs from the fitting receipt")
    if (result["selected"] == "deployed" or digest(factors) != result["selected_sha256"]
            or weights["head_alignment.safetensors"] != result["initial"]):
        raise ValueError("no verified replacement for the fitted head")
    required = {k for k in weights if k == "source.json" or k.endswith(".safetensors")}
    required.remove("folded_gate.safetensors")  # Rebuilt by the measured folded operator.
    if any(digest(package / k) != weights[k] for k in required):
        raise ValueError("the fit and deployment use different source or weight files")

    spec = extend(spec, tactics, package, parent)
    folded = parent + "-folded"
    previous_recipe = json.loads((student / "recipe.json").read_text())
    trained_fold, = [s for s in previous_recipe["stages"] if s["plugin"] == "folded_gate"]
    if spec["operators"][folded] != trained_fold:
        raise ValueError("the folded projections have different tactics or parent factors")
    stages = spec["strategies"][folded]
    head, = [s for s in stages if spec["operators"][s]["plugin"] == "head_alignment"]
    original = spec["operators"][head]
    if original["sha256"] != result["initial"]:
        raise ValueError("the deployed head differs from the starting fit")
    name = folded + "-wave"
    operator = name + "-head"
    spec["operators"][operator] = {**original, "sha256": result["selected_sha256"]}
    if head in spec["requirements"]:
        spec["requirements"][operator] = spec["requirements"][head].copy()
    spec["strategies"][name] = [operator if s == head else s for s in stages]
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "package", "student", "tactics", "fit", "factors", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--parent", required=True)
    args = parser.parse_args()
    spec = build(json.loads(args.catalog.read_text()), args.parent, args.package, args.student,
                 args.tactics, args.fit, args.factors)
    args.output.write_text(json.dumps(spec, indent=2) + "\n")
