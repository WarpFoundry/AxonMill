"""Seal a short-batch MLP precision assignment selected on the search panel."""

import argparse
import json
from pathlib import Path

from axonmill.source import digest


def extend(spec, parent, receipt):
    results = json.loads(receipt.read_text())
    search = results["results"]["search"]["median_ms"]
    stages = list(spec["strategies"][parent])
    key, = [key for key in stages if spec["operators"][key].get("plugin") == "svd_gate"
            and spec["operators"][key].get("projection", "mlp-gate-up") == "mlp-gate-up"]
    gdn, = [spec["operators"][key] for key in stages if spec["operators"][key].get("projection") == "gdn-input-pair"]
    stage = spec["operators"][key]
    counts = [(m, g) for m, g in results["configs"] if g == len(gdn["names"])]
    winner = min(counts, key=lambda c: search[str(c)])
    if winner[0] >= len(stage["names"]) or search[str(winner)] * 1.03 > search[str((len(stage["names"]), winner[1]))]:
        raise ValueError("no short-batch MLP assignment cleared the timing margin")
    route = dict(batch=4, min_tokens=256, max_tokens=320, names=stage["names"][winner[0]:])
    name = key + "-short-batch"
    spec["operators"][name] = dict(stage, eager_fp8=route, timing_sha256=digest(receipt))
    spec["requirements"][name] = spec["requirements"][key]
    stages[stages.index(key)] = name
    spec["strategies"][parent + "-short-batch"] = stages
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "receipt", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--parent", required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(extend(json.loads(a.catalog.read_text()), a.parent, a.receipt), indent=2) + "\n")
