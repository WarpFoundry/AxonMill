"""Compare native workers under identical direct stream conditions."""
import argparse
import json
from pathlib import Path

from .select_batch import digest
from .select_placement import LENGTHS
from .stream_screen import compare, paired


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
