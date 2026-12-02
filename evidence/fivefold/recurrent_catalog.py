"""Select repeatable singleton DeltaNet routes against a package's measured service capacities."""

import argparse
import json
from pathlib import Path

from axonmill.package import package_hashes
from axonmill.source import digest


def extend(spec, parent, package, receipt):
    report = json.loads(receipt.read_text())
    if report["package"] != package_hashes(package):
        raise ValueError("the recurrence measurement used different model bytes")
    recipe = json.loads((package / "recipe.json").read_text())
    if recipe["stages"] != [spec["operators"][k] for k in spec["strategies"][parent]]:
        raise ValueError("incorrect parent strategy")
    capture, = (s for s in recipe["bindings"] if s["module"] == "text_step")
    cases = [c for c in report["cases"].values() if c["batch"] == 1]
    groups = {}
    for case in cases:
        width = next((w for w in capture["prefill_widths"] if w * 3 <= case["length"] * 4 <= w * 4), None)
        if width in capture["warm_prefill"]:
            groups.setdefault(width, []).append(case)
    choices = {}
    for width, values in groups.items():
        trials = [{t["tile"]: min(c["native_ms"]) / t["ms"] for t in c["variants"]
                   if t["tile"] == 64 and t["repeat_exact"] and max(t[k]["relative_l2"] for k in ("output", "state")) < .004}
                  for c in values]
        for tile in set.intersection(*map(set, trials)):
            if min(t[tile] for t in trials) >= 1.15:
                choices.setdefault(tile, []).append(width)
    if not choices:
        raise ValueError("no singleton consumer satisfies the measured timing and error bounds")
    heads, = {c["heads"] for c in cases}
    tile, widths = max(choices.items(), key=lambda kv: len(kv[1]))
    name = parent + "-recurrent-vtile"
    runtime = Path(__file__).resolve().parents[2] / "axonmill/runtime"
    spec["operators"][name] = dict(plugin="recurrent_vtiles", tile=tile, widths=sorted(widths),
                                   heads=heads, sms=report["sms"], flashinfer=report["flashinfer"],
                                   receipt=digest(receipt),
                                   kernel_sha256=digest(runtime / "recurrent_vtiles.py"),
                                   graph_sha256=digest(runtime / "text_prefill.py"))
    spec["requirements"][name] = dict(compute_major=[12], gate_dtype="BF16")
    spec["strategies"][name] = [*spec["strategies"][parent], name]
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "package", "receipt", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--parent", required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(extend(json.loads(a.catalog.read_text()), a.parent, a.package, a.receipt),
                                   indent=2) + "\n")
