"""Compare native workers under identical direct stream conditions."""
import argparse
import json
from pathlib import Path

from .select_batch import digest
from .select_placement import measurements


def compare(report, *, reverse=False):
    base, candidate = report["control"], report["identity"]
    old, new = digest(base["worker_sha256"]), digest(candidate["worker_sha256"])
    if old == new or dict(base, worker_sha256=new) != candidate:
        raise ValueError("only the worker may differ")
    binding = {}
    # Legacy archives predate both identifiers. Never accept a partial binding.
    if "device_sha256" in report or "plan_sha256" in candidate:
        binding = dict(device_sha256=digest(report.get("device_sha256")),
                       plan_sha256=digest(candidate.get("plan_sha256")))
    runs = report["runs"]
    if [row["worker_sha256"] for row in runs] != [old, new, new, old]:
        raise ValueError("expected reversed worker runs")
    config = runs[0]["runtime"]
    turns = config.get("stream_turns", 1)
    if (type(turns) is not int or not 1 <= turns <= 16
            or config["cpu_placement"] not in ("inherit", "compact", "pair")
            or any(row["runtime"] != config for row in runs)):
        raise ValueError("different worker launch settings")
    metrics = measurements(report, (config["cpu_placement"],)*2)
    # Validate the recorded launch sequence before aligning the measurements
    # to the first report's control. Preserve each chronological pair.
    if reverse:
        old, new = new, old
    orders = []
    for group in (metrics, metrics[::-1]):
        control, trial = group[1::-1] if reverse else group[:2]
        ratios = {}
        for length, value in trial["by_length"].items():
            ref = control["by_length"][length]
            ratios[length] = dict(first=ref["first_ms"]/value["first_ms"],
                                  decode=value["decode_ids_per_s"]/ref["decode_ids_per_s"],
                                  worst_decode=ref["worst_remaining_ms"]/value["worst_remaining_ms"])
        orders.append(dict(speedup=ratios, peak_delta_mib=trial["peak_mib"]-control["peak_mib"]))
    return dict(**binding, control=old, candidate=new, hardware=report["hardware"], turns=turns, orders=orders,
                minimum_speedup={k: min(row[k] for order in orders for row in order["speedup"].values())
                                 for k in ("first", "decode", "worst_decode")})


def paired(first, second, *, reverse_second=False):
    expected = ("control", "identity") if reverse_second else ("identity", "control")
    if (first["identity"], first["control"]) != tuple(second[key] for key in expected):
        raise ValueError("different comparison workers or deployments")
    for key in ("hardware", "host_sha256", "sdk_sha256", "prompts_sha256",
                "tokenizer_sha256", "capacity"):
        if first[key] != second[key]:
            raise ValueError("different comparison inputs")
    if (first["runs"][0]["runtime"] != second["runs"][0]["runtime"] or
            [s["ids"] for s in first["runs"][0]["samples"]] != [s["ids"] for s in second["runs"][0]["samples"]]):
        raise ValueError("different comparison streams")
    results = [compare(first), compare(second, reverse=reverse_second)]
    if results[0].get("device_sha256") != results[1].get("device_sha256"):
        raise ValueError("different comparison devices")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs=2, type=Path)
    parser.add_argument("--reverse-second", action="store_true",
                        help="require swapped control and candidate roles in the second report")
    args = parser.parse_args()
    reports = [json.loads(path.read_bytes()) for path in args.reports]
    print(json.dumps(paired(*reports, reverse_second=args.reverse_second), indent=2))
