"""Build a compensated FP4 strategy from measured preparation and GEMM improvements."""

import argparse
import json
from pathlib import Path

from axonmill.package import package_hashes


def extend(spec, parent, package, tactics, preparation, minimum):
    fingerprint = package_hashes(package)
    if any(report["package"] != fingerprint for report in [tactics, *preparation]):
        raise ValueError("FP4 measurements do not match the parent package")
    stages = spec["strategies"][parent]
    options = {}
    for case in tactics["cases"]:
        geometry = tuple(case["shape"])
        options[case["layer"], geometry] = {}
        valid = [t for t in case["trials"] if t["max_abs"] == 0]
        if valid:
            win = min(valid, key=lambda t: t["ms"])
            if case["standard_ms"] >= minimum * win["ms"]:
                options[case["layer"], geometry]["product"] = win["tile"]
    for report in preparation:
        for (layer, shape), entry in options.items():
            match = report["cases"].get(str(shape[0]))
            if layer != report["layer"] or match is None:
                continue
            valid = [t for t in match["trials"] if not any(t[k] for k in
                     ("unequal_code_bytes", "unequal_scale_bytes", "low_relative", "output_relative"))]
            if valid:
                win = min(valid, key=lambda t: t["product_ms"])
                if match["standard_product_ms"] >= minimum * win["product_ms"]:
                    entry["prepare"] = win["tile"]
    members = []
    for key in stages:
        stage = spec["operators"][key]
        if stage.get("plugin") == "svd_gate":
            routes = [dict(shape=list(shape), **entry) for (layer, shape), entry in options.items()
                      if entry and (layer in stage["names"] or layer + ".gate_up" in stage["names"])]
            if routes:
                new = key + "-measured-fp4"
                spec["operators"][new] = dict(stage, sm120_routes=routes, route_versions=tactics["versions"])
                spec["requirements"][new] = dict(spec["requirements"][key])
                key = new
        members.append(key)
    if members == stages:
        raise ValueError("no eligible measured FP4 routes")
    spec["strategies"][parent + "-measured-fp4"] = members
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "package", "tactics", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--preparation", type=Path, nargs="+", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--minimum", type=float, default=1.03)
    a = p.parse_args()
    spec = extend(json.loads(a.catalog.read_text()), a.parent, a.package, json.loads(a.tactics.read_text()),
                  [json.loads(f.read_text()) for f in a.preparation], a.minimum)
    a.output.write_text(json.dumps(spec, indent=2) + "\n")
