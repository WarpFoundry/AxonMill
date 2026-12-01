"""Rebuild the gate-off control for a sealed package, preserving every fitted weight."""

import argparse
from pathlib import Path
import json
import shutil
from tempfile import TemporaryDirectory

from axonmill.package import package_hashes
from axonmill.plugins.gdn_conv_layout import apply
from axonmill.source import link


def create(source, output):
    recipe = json.loads((source / "recipe.json").read_text())
    stage, = [s for s in recipe["stages"] if s.get("plugin") == "gdn_conv_layout" and s.get("project_gates")]
    bound, = [s for s in recipe["bindings"] if s.get("module") == "gdn_conv_layout" and s.get("project_gates")]
    del stage["project_gates"], bound["project_gates"]
    files = package_hashes(source)
    if (source / "joint_prefill.safetensors").exists():
        raise ValueError("the gate control currently targets separate original FP8 projection weights")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as work:
        work = Path(work)
        built = work / "control"
        for name in files:
            link(source / name, built / name)
        link(source / "architecture.py", work / "architecture.py")
        generated, = apply(work, stage)
        if bound != generated:
            raise ValueError("rebuilt control changed another convolution setting")
        changed = {"recipe.json"}
        for cls in generated["classes"]:
            name = f"layout_{cls}.py"
            (work / name).replace(built / name)
            changed.add(name)
        rewritten = work / "updated-recipe.json"
        rewritten.write_text(json.dumps(recipe, indent=2))
        rewritten.replace(built / "recipe.json")
        control = package_hashes(built)
        if {k for k, v in files.items() if control[k] != v} != changed:
            raise ValueError("unexpected differences in the gate control")
        built.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    create(args.source, args.output)
