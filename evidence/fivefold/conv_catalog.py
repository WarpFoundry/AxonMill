"""Extend a strategy with register convolution schedules that improve both input layouts."""

import argparse
import json
from pathlib import Path

from axonmill.source import digest


def measured_routes(receipt):
    report = json.loads(receipt.read_text())["cases"]
    routes = []
    for panel, low, high in (("short", 256, 384), ("long", 960, 1024)):
        for batch in (1, 4):
            timings = []
            for layout in ("dense", "joint"):
                case = report[f"{panel}/b{batch}/{layout}"]
                if not low <= case["length"] <= high:
                    raise ValueError("calibration shape outside the intended dispatch range")
                timings.append({
                    tuple(t[k] for k in ("streams", "channels", "steps", "warps", "channel_first")):
                    min(case["baseline_ms"]) / t["ms"] for t in case["trials"] if t["mismatches"] == 0
                })
            shared = timings[0].keys() & timings[1].keys()
            score, tile = max((min(t[x] for t in timings), x) for x in shared)
            if score >= 1.05:
                routes.append(dict(batch=batch, min_length=low, max_length=high, tile=list(tile)))
    if not routes:
        raise ValueError("no bit-identical route improves both QKV layouts by five percent")
    return routes


def extend(spec, strategy, receipt):
    routes = measured_routes(receipt)
    name = strategy + "-stream-conv"
    spec["operators"][name] = dict(plugin="stream_conv", routes=routes, study_sha256=digest(receipt))
    spec["requirements"][name] = dict(compute_major=[12], gate_dtype="BF16")
    spec["strategies"][name] = [*spec["strategies"][strategy], name]
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "receipt", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--strategy", required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(extend(json.loads(a.catalog.read_text()), a.strategy, a.receipt), indent=2) + "\n")
