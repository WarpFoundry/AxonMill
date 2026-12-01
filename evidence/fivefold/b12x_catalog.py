"""Add measured B12x shapes from a sealed parent to its existing catalog strategy."""

import argparse
import json
from pathlib import Path
import re

from safetensors import safe_open
from axonmill.package import package_hashes


def extend(spec, parent, report, package, minimum):
    if package_hashes(package) != report["package"]:
        raise ValueError("B12x measurements belong to another parent package")
    names = {"gate_up": ("mlp.gate_proj", "mlp.up_proj"), "down": ("mlp.down_proj",),
             "qkv": ("linear_attn.in_proj_qkv",), "out": ("linear_attn.out_proj",)}
    routes = []
    with safe_open(package / "fp8.safetensors", framework="pt") as f:
        for case, measurement in report["cases"].items():
            if measurement["speedup"] < minimum:
                continue
            if "shape" in measurement:
                geometry = measurement["shape"]
            else:
                # The original four-projection receipt predates embedded GEMM geometry.
                op, m = case.split("/")
                shapes = [f.get_slice("model.language_model.layers.0." + name + ".weight.codes").get_shape()
                          for name in names[op]]
                if len({k for _, k in shapes}) != 1:
                    raise ValueError("incompatible jointly projected inputs")
                geometry = [int(m), sum(n for n, _ in shapes), shapes[0][1]]
            a, b, swap, prefetch = re.fullmatch(r"(\d+)x(\d+)/swap=([01])/prefetch=([01])", measurement["best"]).groups()
            routes.append(dict(shape=geometry, tile=[int(a),int(b)],
                               swap=bool(int(swap)), prefetch=bool(int(prefetch))))
    if not routes:
        raise ValueError("no measured shape meets the requested gain")
    original, = [k for k in spec["strategies"][parent] if spec["operators"][k]["plugin"] == "mxfp8"]
    key = original+"-b12x"
    spec["operators"][key] = dict(spec["operators"][original], b12x=dict(routes=routes, versions=report["versions"]))
    spec["requirements"][key] = spec["requirements"].get(original, dict(compute_major=[12], gate_dtype="BF16"))
    spec["strategies"][parent+"-b12x"] = [key if k==original else k for k in spec["strategies"][parent]]
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "report", "package", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--parent", required=True)
    p.add_argument("--minimum", type=float, default=1.05)
    args = p.parse_args()
    args.output.write_text(json.dumps(extend(json.loads(args.catalog.read_text()), args.parent,
                                json.loads(args.report.read_text()), args.package, args.minimum), indent=2)+"\n")
