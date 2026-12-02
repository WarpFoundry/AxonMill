"""Select measured attention packing and output kernels for compatible model layers."""

import argparse
import json
from pathlib import Path

from axonmill.package import package_hashes
from axonmill.source import digest


def build(spec, package, report, parent):
    result = json.loads(report.read_text())
    files = package_hashes(package)
    stages = [spec["operators"][k] for k in spec["strategies"][parent]]
    if files != result["packages"] or stages != json.loads((package / "recipe.json").read_text())["stages"]:
        raise ValueError("timing and recipe identities do not match the selected package")
    rotary, = [s for s in stages if s["plugin"] == "prefill_rotary"]
    if any(result["sigmoid_sweep"]["output_byte_mismatches"].values()):
        raise ValueError("gate rounding changed an FP8 result in the exhaustive BF16 input sweep")
    intervals = {}
    for case in result["cases"].values():
        trial, = [t for t in case["trials"] if t["tile"] == [4, 256, 4]]
        if (trial["mismatches"] or trial["ms"] * 1.1 > min(case["reference_ms"])
                or case["width"] != rotary["dim"] * rotary["q_heads"]):
            raise ValueError("output packing missed fidelity or speed on a measured shape")
        if case["packed"]:
            pack = case["input_pack"]
            chosen, = [t for t in pack["trials"] if t["rows"] == t["warps"] == 4]
            if any(chosen["mismatches"]) or chosen["ms"] * 1.1 > min(pack["reference_ms"]):
                raise ValueError("packed attention preparation missed fidelity or speed")
        intervals.setdefault(case["batch"], []).append(case["length"])
    name = parent + "-attn-output"
    source = Path(__file__).resolve().parents[2] / "axonmill"
    spec["operators"][name] = dict(
        plugin="attention_output", dim=rotary["dim"], heads=rotary["q_heads"], kv_heads=rotary["kv_heads"],
        bounds=[[b,min(lengths),max(lengths)] for b,lengths in sorted(intervals.items())],
        inputs={k:files[k] for k in ("text_prefill.py","grouped_attention_forward.py","varlen_attention.py")},
        kernel_sha256=digest(source / "runtime/attention_output.py"),
        compiler_sha256=digest(source / "plugins/attention_output.py"),
        measurement=digest(report),
    )
    spec["requirements"][name] = dict(compute_major=[12], gate_dtype="BF16")
    spec["strategies"][name] = [*spec["strategies"][parent], name]
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "package", "report", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--parent", required=True)
    args = parser.parse_args()
    spec = build(json.loads(args.catalog.read_text()), args.package, args.report, args.parent)
    args.output.write_text(json.dumps(spec, indent=2) + "\n")
