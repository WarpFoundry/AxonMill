"""Compare native workers under identical direct stream conditions."""
import argparse
import json
from pathlib import Path

from .select_batch import digest
from .select_placement import LENGTHS, measurements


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


def control_costs(report, profiles):
    """Attach independent length-matched GPU spans without mixing timing sources."""
    from .compare_workers import phase_cost

    base = report["control"]
    expected = {key: digest(base[key]) for key in
                ("graph_sha256", "weights_sha256", "plan_sha256", "worker_sha256")}
    runtime = report["runs"][0]["runtime"]
    expected.update(host_sha256=report["host_sha256"], hardware=report["hardware"],
                    direct_stream=base["direct_stream"], decode_steps=report["generated"]-1)
    if base["direct_stream"] != dict(turns=runtime.get("stream_turns", 1),
                                     cpu_placement=runtime["cpu_placement"]):
        raise ValueError("different deployed stream")
    costs = {}
    for profile in profiles:
        n = profile["prompt_tokens"]
        if (type(n) is not int or n not in LENGTHS or n in costs or
                any(profile.get(k) != v for k, v in expected.items())):
            raise ValueError("duplicate length or different control profile")
        costs[n] = {}
        for phase in ("prefill", "decode"):
            timing = profile[phase]["mean_request"]
            values = phase_cost(profile, phase)
            span = values["span_us"]
            busy = values["projection_us"] + values["other_kernel_us"]
            costs[n][phase] = dict(**values, copy_bytes=timing["copy_bytes"],
                                   projection_fraction=values["projection_us"]/span,
                                   gap_only_speedup_limit=span/busy)
    if set(costs) != set(LENGTHS):
        raise ValueError("missing control profile length")
    return costs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs=2, type=Path)
    parser.add_argument("--reverse-second", action="store_true",
                        help="require swapped control and candidate roles in the second report")
    parser.add_argument("--control-profiles", nargs=len(LENGTHS), type=Path,
                        help="verified CUPTI profiles with copy tracing for the first report's control")
    args = parser.parse_args()
    reports = [json.loads(path.read_bytes()) for path in args.reports]
    result = paired(*reports, reverse_second=args.reverse_second)
    if args.control_profiles:
        profiles = [json.loads(p.read_bytes()) for p in args.control_profiles]
        result = dict(comparisons=result, control_costs=control_costs(reports[0], profiles))
    print(json.dumps(result, indent=2, allow_nan=False))
