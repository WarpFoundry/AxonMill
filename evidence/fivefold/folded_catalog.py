"""Select a common folded GEMM tactic per measured size interval and projection geometry."""

import argparse
import json
from pathlib import Path

from axonmill.source import digest


def routes(cases):
    result = []
    for ref in (("297", "320"), ("1024", "1208", "4096")):
        measured = []
        for m in ref:
            measured.append(
                {
                    (t["tile"], tuple(t["gemm_tile"][0]), t["gemm_tile"][2], t["gemm_tile"][3]): t["speedup"]
                    for t in cases[m]["alternatives"]
                    if t["terms"] == 4
                    and t["input_path"] == "fused"
                    and "gemm_tile" in t
                    and t["relative_rms"] < 0.02
                }
            )
        common = set.intersection(*map(set, measured))
        if not common:
            continue
        gain, (tile, matrix, swap, prefetch) = max((min(d[k] for d in measured), k) for k in common)
        if gain >= 1.03:
            result.append(
                dict(
                    low=int(ref[0]),
                    high=int(ref[-1]),
                    encoder=tile,
                    matrix=list(matrix),
                    swap=swap,
                    prefetch=prefetch,
                )
            )
    return result


def extend(spec, receipt, package, parent):
    report = json.loads(receipt.read_text())
    selected = {}
    meta = json.loads((package / "recipe.json").read_text())
    from safetensors import safe_open

    parents = {}
    for role, filename in (("mlp", "svd_gate.safetensors"), ("gdn", "svd_gdn_pair.safetensors")):
        if digest(package / filename) != report["package"][filename]:
            raise ValueError("tactic receipt belongs to different weights")
        case = report["results"][role]
        rules = routes(case["rows"])
        with safe_open(package / filename, framework="pt") as f:
            key = case["layer"] + (".gate_up" if role == "mlp" else "") + ".codes"
            n, half = f.get_slice(key).get_shape()
        if rules:
            selected[f"{n}x{half * 2}"] = rules
            parents[filename] = report["package"][filename]
    parentspec = [spec["operators"][k] for k in spec["strategies"][parent]]
    if meta["stages"] != parentspec or not selected:
        raise ValueError("missing compatible measured strategy")
    name = parent + "-folded"
    spec["operators"][name] = dict(
        plugin="folded_gate", parents=parents, routes=selected, receipt=digest(receipt)
    )
    spec["requirements"][name] = dict(compute_major=[12], gate_dtype="BF16")
    spec["strategies"][name] = [*spec["strategies"][parent], name]
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "receipt", "package", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--parent", required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(extend(json.loads(a.catalog.read_text()), a.receipt, a.package, a.parent), indent=2) + "\n"
    )
