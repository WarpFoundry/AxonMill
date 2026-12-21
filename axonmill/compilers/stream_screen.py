"""Compare native workers under identical direct stream conditions."""
from statistics import median
import json
from pathlib import Path

from .select_batch import digest
from .select_regions import read_report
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


def screen(pairs):
    """Compare one worker change across distinct checkpoints on the same GPU."""
    if len(pairs) < 2:
        raise ValueError("expected at least two checkpoint pairs")
    binding = None
    results = {}
    weights = set()
    for forward, reverse in pairs:
        comparisons = paired(forward, reverse, reverse_second=True)
        base = forward["control"]
        config = forward["runs"][0]["runtime"]
        stream = dict(turns=config.get("stream_turns", 1), cpu_placement=config["cpu_placement"])
        if base["direct_stream"] != stream:
            raise ValueError("stream differs from deployment")
        context = dict(control=base["worker_sha256"], candidate=forward["identity"]["worker_sha256"],
                       device=digest(forward["device_sha256"]), runtime=config,
                       **{k: forward[k] for k in ("host_sha256", "sdk_sha256", "hardware", "capacity")})
        if binding is not None and context != binding:
            raise ValueError("different worker pair, device or runtime")
        binding = context
        checkpoint = base["checkpoint_sha256"]
        if checkpoint in results or base["weights_sha256"] in weights:
            raise ValueError("repeated checkpoint or weights")
        weights.add(base["weights_sha256"])
        orders = [order for report in comparisons for order in report["orders"]]
        runs = forward["runs"] + reverse["runs"]
        peak_delta = max(order["peak_delta_mib"] for order in orders)
        failures = ["peak_mib"] if peak_delta > 0 else []
        lengths = {}
        for length in LENGTHS:
            phases = {}
            for phase, field in (("first", "first_ms"), ("decode", "remaining_ms")):
                def pooled(worker):
                    return median(s[field] for r in runs if r["worker_sha256"] == worker
                                  for s in r["samples"] if s["length"] == length)
                before, after = pooled(context["control"]), pooled(context["candidate"])
                minimum = min(o["speedup"][str(length)][phase] for o in orders)
                phases[phase] = dict(control_ms=before, candidate_ms=after, speedup=before/after,
                                     minimum_order_speedup=minimum)
                if after > before or minimum < 1:
                    failures.append(f"{phase}@{length}")
            lengths[str(length)] = phases
        results[checkpoint] = dict(plan_sha256=base["plan_sha256"], weights_sha256=base["weights_sha256"],
                                   lengths=lengths, max_peak_delta_mib=peak_delta, regressions=failures)
    return dict(schema="decoder-worker-screen-v1", **binding, checkpoints=results,
                no_regression=not any(r["regressions"] for r in results.values()))


def run(args):
    result = screen([tuple(json.loads(read_report(path)) for path in pair) for pair in args.pair])
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["no_regression"]:
        raise SystemExit(1)


def register(commands):
    cmd = commands.add_parser("screen-workers-v1", allow_abbrev=False,
                              help="compare a worker change across checkpoints in both launch orders")
    cmd.add_argument("--pair", action="append", nargs=2, type=Path, required=True,
                     metavar=("FORWARD", "REVERSE"))
    cmd.set_defaults(run=run)
