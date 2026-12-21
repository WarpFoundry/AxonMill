"""Replay original custom exports, without decomposition or framework kernels."""
import json
from pathlib import Path
import sys
import tempfile

from axonmill.compilers.direct_calls import build, sha
from .check_dynamic_operator import examples, sources


def bindings(suffix, operation="demo.square"):
    yield dict(domain="demo", name="square" if suffix == ".pt2" else "Square",
               version=None if suffix == ".pt2" else 1, arguments=["x"], operation=operation,
               contract="pure-bf16-same-shape")


def check(host, library, root):
    sources(root)
    cases, expected = examples()
    reports = {}
    for fmt in ("onnx", "pt2"):
        dest = root/fmt
        result = build(host, root/("input."+fmt), dest, library, [bindings], cases, expected,
                       rows=(1, 8), iterations=3)
        result["package"] = {p.name: sha(p) for p in sorted((dest/"package").iterdir())}
        reports[fmt] = result
    if reports["onnx"]["package"] != reports["pt2"]["package"]:
        raise ValueError("different direct deployments")
    try:
        build(host, root/"input.onnx", root/"wrong", library,
              [lambda suffix: bindings(suffix, "demo.incorrect")], cases, expected,
              rows=(1, 8), iterations=3)
    except ValueError as error:
        if "outputs differ" not in str(error) or (root/"wrong").exists():
            raise
    else:
        raise ValueError("incorrect library was accepted")
    reports["incorrect_rejected"] = True
    return reports


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp)), indent=2))
