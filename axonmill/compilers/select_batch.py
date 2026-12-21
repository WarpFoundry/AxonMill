"""Screen graph session widths against matched warm request bursts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from . import strategies
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from axonmill.compilers import strategies

DENOISER_MIN_SPEEDUP = 1.03


def digest(value):
    if not isinstance(value, str) or len(value) != 64 or len(bytes.fromhex(value)) != 32:
        raise ValueError("invalid replay digest")
    return value


def validate_workloads(panel):
    if (not isinstance(panel, dict) or set(panel) != {"schema", "bursts"}
            or panel["schema"] != "decoder-width-workloads-v1"
            or not isinstance(panel["bursts"], list)):
        raise ValueError("expected decoder-width-workloads-v1")
    seen = set()
    for burst in panel["bursts"]:
        if not isinstance(burst, dict) or set(burst) != {"prompt_lengths", "generated"}:
            raise ValueError("invalid decoder burst")
        lengths, count = burst["prompt_lengths"], burst["generated"]
        if (not isinstance(lengths, list) or not lengths
                or any(type(n) is not int or n <= 0 for n in [*lengths, count])):
            raise ValueError("invalid decoder burst lengths")
        seen.add((tuple(lengths), count))
    if len(seen) < 2:
        raise ValueError("expected at least two distinct decoder bursts")
    return hashlib.sha256(json.dumps(panel, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_bindings(report):
    """Validate the weakest per-node peak across the actual forward workloads."""
    widths = report["widths"]
    summary = report.get("operator_widths")
    if not isinstance(summary, list) or len(summary) != len(widths):
        raise ValueError("missing binding summary")
    weakest = [dict.fromkeys(ops, w) for ops, w in zip(summary, widths, strict=True)]
    for trial in report["trials"]:
        rows = trial.get("binding_widths")
        if not isinstance(rows, list) or len(rows) != len(widths):
            raise ValueError("replay each workload with binding traces before screening coverage")
        for w, ops, peaks in zip(widths, rows, weakest, strict=True):
            if not isinstance(ops, dict) or ops.keys() != peaks.keys():
                raise ValueError("inconsistent binding operators")
            for key, value in ops.items():
                if type(value) is not int or not (value == 0 or 2 <= value <= min(w, len(trial["prompt_lengths"]))):
                    raise ValueError("invalid workload binding width")
                peaks[key] = min(peaks[key], value)
    if weakest != summary:
        raise ValueError("operator widths disagree with workload bindings")


def paired_metrics(samples, orders, n):
    """Recompute speed ratios and strict paired wins from the measured order."""
    if (len(samples) != n or len(orders) < 3
            or any(any(type(x) is not int for x in order)
                   or sorted(order) != list(range(n)) for order in orders)
            or set(order[0] for order in orders) != set(range(n))
            or any(len(row) != len(orders) or any(type(x) not in (int, float)
                   or not math.isfinite(x) or x <= 0 for x in row) for row in samples)):
        raise ValueError("incomplete paired replay")
    reference = median(samples[0])
    return [(reference/median(row), sum(x < y for x, y in zip(row, samples[0], strict=True)))
            for row in samples]


def paired_scores(trials, n, diffusion):
    """Use the worst median ratio and require a paired majority on each burst."""
    scores = [math.inf]*n
    workloads = set()
    for trial in trials:
        digest(trial["output_sha256"])
        if diffusion:
            steps = trial["steps"]
            if not isinstance(steps, list) or not steps or any(type(v) is not int or not 1 <= v <= 50 for v in steps):
                raise ValueError("invalid diffusion workload")
            workloads.add(tuple(steps))
        else:
            lengths, count = trial["prompt_lengths"], trial["generated"]
            if not lengths or any(type(x) is not int or x <= 0 for x in [*lengths, count]):
                raise ValueError("invalid workload")
            workloads.add((tuple(lengths), count))
        samples, orders = trial["burst_ms"], trial["orders"]
        for i, (gain, wins) in enumerate(paired_metrics(samples, orders, n)):
            if i and wins <= len(orders)/2:
                gain = 0
            scores[i] = min(scores[i], gain)
    if len(workloads) < 2:
        raise ValueError("need at least two distinct bursts")
    return scores


def screen(report, budget, *, require_shared=(), selector=strategies.speed):
    task = report.get("task", "forward")
    if task not in ("forward", "diffuse"):
        raise ValueError("unknown batch task")
    diffusion = task == "diffuse"
    widths = report["widths"]
    n = len(widths)
    memory = report["session_mib"]
    if (type(memory) is not int or memory <= 0 or type(budget) is not int or budget < memory
            or n < 2 or widths[0] != 1 or len(set(widths)) != n
            or any(type(w) is not int or not 1 <= w <= 8 for w in widths)):
        raise ValueError("invalid session widths or insufficient session budget")
    if not isinstance(report["hardware"], str) or not report["hardware"].strip():
        raise ValueError("missing hardware")
    for name in ("graph_sha256", "host_sha256", "worker_sha256", "weights_sha256", "diagnostic_sha256"):
        digest(report[name])
    sessions = report.get("max_sessions")
    fixed = diffusion or "max_sessions" in report
    if fixed and (type(sessions) is not int or not max(widths) <= sessions <= 64
                  or sessions*memory > budget):
        raise ValueError("insufficient budget or invalid admission limit")
    if fixed and not diffusion:
        digest(report["device_sha256"])
        if report["scheduler"] not in ("interactive", "interactive-resident", "interactive-measured", "round-robin"):
            raise ValueError("invalid decoder scheduler")
    phases = ("denoise",) if diffusion else ("prefill", "decode")
    for width, trace in zip(widths, report["shared_requests"], strict=True):
        if set(trace) != set(phases):
            raise ValueError("wrong phase observations")
        for phase in phases:
            seen = trace[phase]
            if type(seen) is not int or not (seen == 0 if width == 1 else 2 <= seen <= width):
                raise ValueError("missing or impossible shared projection")
    # Each entry is the minimum peak over all physical nodes of that kind.
    # A single shared GEMM cannot prove coverage of an entire denoising phase.
    covered = {0}
    if require_shared or "operator_widths" in report:
        coverage = report.get("operator_widths")
        if not isinstance(coverage, list) or len(coverage) != n:
            raise ValueError("expected operator coverage per width")
        for i, ops in enumerate(coverage):
            if not isinstance(ops, dict) or not ops or ops.keys() != coverage[0].keys():
                raise ValueError("inconsistent operator coverage")
            for key, value in ops.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("invalid operator name")
                phase, _, kind = key.partition(".")
                if not diffusion and (phase not in phases or not kind):
                    raise ValueError("expected phase-qualified operator")
                limit = report["shared_requests"][i]["denoise"] if diffusion else widths[i]
                if type(value) is not int or not (value == 0 or 2 <= value <= limit):
                    raise ValueError("invalid observed operator width")
            if not set(require_shared).issubset(ops):
                raise ValueError("requested operator missing from replay")
            if all(ops[k] == widths[i] for k in require_shared):
                covered.add(i)
    else:
        covered.update(range(n))
    if not diffusion and (require_shared or "diagnostic_operator_widths" in report
                          or any("binding_widths" in t for t in report["trials"])):
        verify_bindings(report)
    if "workloads_sha256" in report:
        bursts = [dict(prompt_lengths=t["prompt_lengths"], generated=t["generated"]) for t in report["trials"]]
        panel = dict(schema="decoder-width-workloads-v1", bursts=bursts)
        if diffusion or validate_workloads(panel) != report["workloads_sha256"]:
            raise ValueError("different decoder width workloads")
    scores = paired_scores(report["trials"], n, diffusion)
    rows = [strategies.Candidate(str(w), (sessions if fixed else w)*memory, speedup=scores[i])
            for i, w in enumerate(widths) if i in covered and
            (not i or scores[i] >= (DENOISER_MIN_SPEEDUP if diffusion else 1.0))]
    best = widths.index(int(strategies.choose(rows, selector, budget)))
    policy = dict(schema="graph-batch-v1", batch_size=widths[best],
                max_session_mib=budget, total_session_mib=memory*widths[best],
                worst_median_speedup=scores[best], hardware=report["hardware"],
                graph_sha256=report["graph_sha256"], weights_sha256=report["weights_sha256"],
                worker_sha256=report["worker_sha256"], host_sha256=report["host_sha256"])
    if fixed:
        policy.update(schema="denoiser-batch-v1" if diffusion else "graph-batch-fixed-v1",
                      max_sessions=sessions, total_session_mib=sessions*memory)
    if fixed and not diffusion:
        policy.update(scheduler=report["scheduler"], device_sha256=report["device_sha256"])
    if "workloads_sha256" in report:
        policy["workloads_sha256"] = report["workloads_sha256"]
    if require_shared:
        policy["required_shared"] = sorted(set(require_shared))
        policy["operator_widths"] = report["operator_widths"][best]
    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--selector", metavar="MODULE:FUNCTION", help="trusted offline choice function")
    parser.add_argument("--require-shared", nargs="+", default=[],
                        help="operators (e.g. decode.rms or group_norm) that must reach the proposed width at every node")
    args = parser.parse_args()
    print(json.dumps(screen(json.loads(args.report.read_bytes()), args.max_session_mib, require_shared=args.require_shared,
                            selector=strategies.load(args.selector) if args.selector else strategies.speed), indent=2))
