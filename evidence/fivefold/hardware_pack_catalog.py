"""Pick a precision-preserving activation packing tile across measured projection geometries."""

import argparse
import json
from pathlib import Path

from axonmill.source import digest

from .conv_catalog import measured_routes


def extend(spec, parent, receipt, convolution):
    cases = json.loads(receipt.read_text())["results"]
    coverage = []
    for case in cases.values():
        coverage.append(
            {
                tuple(t["tile"]): case["reference_ms"] / t["ms"]
                for t in case["trials"]
                if not t["unequal_codes"] and not t["unequal_scales"]
            }
        )
    common = set.intersection(*map(set, coverage))
    gain, tile = max((min(c[t] for c in coverage), t) for t in common)
    if gain < 1.05:
        raise ValueError("no verified tile clears five percent across all measured shapes")
    name = parent + "-hardware-pack"
    spec["operators"][name] = dict(
        plugin="hardware_fp4_pack", width=1024, tile=list(tile), timing_sha256=digest(receipt)
    )
    spec["requirements"][name] = dict(compute_major=[12], gate_dtype="BF16")
    members = list(spec["strategies"][parent])
    (old,) = [key for key in members if spec["operators"][key]["plugin"] == "stream_conv"]
    corrected = old + "-matched-reductions"
    spec["operators"][corrected] = dict(
        plugin="stream_conv", routes=measured_routes(convolution), study_sha256=digest(convolution)
    )
    spec["requirements"][corrected] = spec["requirements"][old]
    members[members.index(old)] = corrected
    spec["strategies"][name] = [*members, name]
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "receipt", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--parent", required=True)
    p.add_argument("--convolution", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(extend(json.loads(a.catalog.read_text()), a.parent, a.receipt, a.convolution), indent=2)
        + "\n"
    )
