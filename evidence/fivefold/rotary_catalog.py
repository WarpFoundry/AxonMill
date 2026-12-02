"""Select full-attention rotary preparation from a byte-exact operator comparison."""

import argparse
import json
from pathlib import Path

from axonmill.package import package_hashes
from axonmill.source import digest


def extend(spec, parent, package, timing):
    report = json.loads(timing.read_text())
    if report["package"] != package_hashes(package):
        raise ValueError("rotary preparation was measured on a different package")
    recipe = json.loads((package / "recipe.json").read_text())
    if recipe["stages"] != [spec["operators"][k] for k in spec["strategies"][parent]]:
        raise ValueError("rotary parent strategy mismatch")
    intervals = {}
    dimensions = set()
    for case in report["cases"].values():
        t, = (t for t in case["trials"] if (t["rows"], t["warps"]) == (1, 4))
        if any(t["mismatches"]) or min(case["baseline_ms"]) < 1.1 * t["ms"]:
            raise ValueError("the measured rotary tile missed correctness or speed")
        intervals.setdefault(case["batch"], []).append(case["length"])
        dimensions.add(tuple(case[k] for k in ("dim", "rotary", "q_heads", "kv_heads")))
    (dim, rotary, q_heads, kv_heads), = dimensions
    if dim & (dim-1) or not 0 < rotary <= dim or rotary % 2:
        raise ValueError("rotary geometry requires an even rotation and power-of-two head dimension")
    stage = parent + "-rotary"
    spec["operators"][stage] = dict(plugin="prefill_rotary", dim=dim, rotary=rotary, q_heads=q_heads,
                                    kv_heads=kv_heads, bounds=[[b, min(ns), max(ns)] for b,ns in sorted(intervals.items())],
                                    inputs={n: report["package"][n] for n in ("text_prefill.py", "grouped_attention_forward.py")},
                                    kernel_sha256=digest(Path(__file__).resolve().parents[2] / "axonmill/runtime/prefill_rotary.py"),
                                    measurement=digest(timing))
    spec["requirements"][stage] = dict(compute_major=[12], gate_dtype="BF16")
    spec["strategies"][stage] = [*spec["strategies"][parent], stage]
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "package", "timing", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--parent", required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(extend(json.loads(a.catalog.read_text()), a.parent, a.package, a.timing), indent=2)+"\n")
