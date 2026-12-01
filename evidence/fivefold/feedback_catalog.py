"""Extend a prefill recipe with the output-weight calibration for its checkpoint."""

import argparse
import json
from pathlib import Path

from axonmill.source import digest


def extend(spec, calibration, parent):
    name = parent + "-fp8-feedback"
    spec["operators"][name] = dict(plugin="fp8_feedback", calibration="${AXONMILL_FP8_FEEDBACK}",
                                   sha256=digest(calibration))
    spec["strategies"][name] = [*spec["strategies"][parent], name]
    spec["requirements"][name] = dict(compute_major=[12], gate_dtype="BF16")
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "calibration", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--parent", required=True)
    args = p.parse_args()
    spec = extend(json.loads(args.catalog.read_text()), args.calibration, args.parent)
    args.output.write_text(json.dumps(spec, indent=2) + "\n")
