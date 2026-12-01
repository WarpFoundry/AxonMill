"""Seal a short-batch MLP precision assignment selected on the search panel."""

import argparse
import json
from pathlib import Path

from axonmill.source import digest


def choose(receipt, names, gdn_count):
    results = json.loads(receipt.read_text())
    search = results["results"]["search"]["median_ms"]
    counts = [(m, g) for m, g in results["configs"] if g == gdn_count]
    winner = min(counts, key=lambda c: search[str(c)])
    if winner[0] >= len(names) or search[str(winner)] * 1.03 > search[str((len(names), winner[1]))]:
        raise ValueError("no short-batch MLP assignment cleared the timing margin")
    return dict(batch=4, min_tokens=256, max_tokens=320, names=names[winner[0] :])


def extend(spec, parent, receipt, alignment=None):
    stages = list(spec["strategies"][parent])
    (key,) = [
        key
        for key in stages
        if spec["operators"][key].get("plugin") == "svd_gate"
        and spec["operators"][key].get("projection", "mlp-gate-up") == "mlp-gate-up"
    ]
    (gdn,) = [
        spec["operators"][key]
        for key in stages
        if spec["operators"][key].get("projection") == "gdn-input-pair"
    ]
    stage = spec["operators"][key]
    route = choose(receipt, stage["names"], len(gdn["names"]))
    name = key + "-short-batch"
    spec["operators"][name] = dict(stage, eager_fp8=route, timing_sha256=digest(receipt))
    spec["requirements"][name] = spec["requirements"][key]
    stages[stages.index(key)] = name
    (head,) = [k for k in stages if spec["operators"][k]["plugin"] == "head_alignment"]
    if alignment is None:
        stages = stages[: stages.index(head)]
    else:
        fitted = head + "-short-batch"
        spec["operators"][fitted] = dict(spec["operators"][head], sha256=digest(alignment))
        spec["requirements"][fitted] = spec.get("requirements", {}).get(head, {})
        stages[stages.index(head)] = fitted
    spec["strategies"][parent + "-short-batch"] = stages
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "receipt", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--parent", required=True)
    p.add_argument("--alignment", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(extend(json.loads(a.catalog.read_text()), a.parent, a.receipt, a.alignment), indent=2)
        + "\n"
    )
