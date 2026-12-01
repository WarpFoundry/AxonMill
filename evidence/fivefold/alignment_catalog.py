"""Extend a measured quantization recipe with its calibrated output alignment."""

import argparse
import json
from pathlib import Path

from axonmill.source import digest


def extend(spec, parent, calibration):
    name = parent + "-aligned"
    spec["operators"][name] = dict(plugin="head_alignment", calibration="${AXONMILL_HEAD_ALIGNMENT}",
                                   sha256=digest(calibration))
    spec["strategies"][name] = [*spec["strategies"][parent], name]
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "calibration", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--parent", required=True)
    args = parser.parse_args()
    spec = extend(json.loads(args.catalog.read_text()), args.parent, args.calibration)
    args.output.write_text(json.dumps(spec, indent=2) + "\n")
