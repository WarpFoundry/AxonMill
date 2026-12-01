"""Add checkpoint-specific compensated FP4 gate strategies to the full-depth catalog."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from axonmill.source import digest


def generate(catalog, calibration, counts, parent="fused-prefix-norm-stack"):
    spec = json.loads(catalog.read_text())
    with safe_open(calibration, framework="pt") as f:
        meta = json.loads(f.metadata()["calibration"])
    recurrent = meta.get("projection") == "gdn-input-pair"
    if recurrent:
        names = [f"model.language_model.layers.{i}.linear_attn" for i in meta["order"]]
    else:
        names = meta["names"]
    fingerprint = digest(calibration)
    for n in counts:
        if not 0 < n <= len(names):
            raise ValueError("invalid selected gate count")
        key = f"compensated-gdn-{n}" if recurrent else f"compensated-gate-{n}"
        spec["operators"][key] = dict(plugin="svd_gate", calibration="${AXONMILL_SVD_CALIBRATION}",
                                      sha256=fingerprint, names=names[:n])
        if recurrent:
            spec["operators"][key].update(projection="gdn-input-pair", calibration="${AXONMILL_SVD_GDN_CALIBRATION}")
        spec["requirements"][key] = dict(compute_major=[12], gate_dtype="BF16")
        spec["strategies"][key] = [*spec["strategies"][parent], key]
    return spec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("catalog", "calibration", "output"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--counts", type=int, nargs="+", default=[6, 12])
    ap.add_argument("--parent", default="fused-prefix-norm-stack", help="base full-depth strategy to extend")
    a = ap.parse_args()
    a.output.write_text(json.dumps(generate(a.catalog, a.calibration, a.counts, a.parent), indent=2) + "\n")
