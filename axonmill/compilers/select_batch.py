"""Screen graph session widths against matched warm request bursts."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def digest(value):
    if not isinstance(value, str) or len(value) != 64 or len(bytes.fromhex(value)) != 32:
        raise ValueError("invalid replay digest")
    return value


def screen(report, budget):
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
    for width, trace in zip(widths, report["shared_requests"], strict=True):
        for phase in ("prefill", "decode"):
            seen = trace[phase]
            if type(seen) is not int or not (seen == 0 if width == 1 else 2 <= seen <= width):
                raise ValueError("missing or impossible shared projection")
    scores = [math.inf]*n
    workloads = set()
    for trial in report["trials"]:
        digest(trial["output_sha256"])
        lengths, count = trial["prompt_lengths"], trial["generated"]
        if not lengths or any(type(x) is not int or x <= 0 for x in [*lengths, count]):
            raise ValueError("invalid workload")
        workloads.add((tuple(lengths), count))
        samples, orders = trial["burst_ms"], trial["orders"]
        if (len(samples) != n or len(orders) < 3
                or any(any(type(x) is not int for x in order)
                       or sorted(order) != list(range(n)) for order in orders)
                or set(order[0] for order in orders) != set(range(n))
                or any(len(row) != len(orders) or any(type(x) not in (int, float)
                       or not math.isfinite(x) or x <= 0 for x in row) for row in samples)):
            raise ValueError("incomplete paired replay")
        for i, row in enumerate(samples):
            wins = sum(x < y for x, y in zip(row, samples[0], strict=True))
            gain = median(samples[0])/median(row)
            if i and wins <= len(orders)/2:
                gain = 0
            scores[i] = min(scores[i], gain)
    if len(workloads) < 2:
        raise ValueError("need at least two distinct bursts")
    eligible = [i for i, w in enumerate(widths) if w*memory <= budget]
    best = max(eligible, key=lambda i: (scores[i], -widths[i]))
    return dict(schema="graph-batch-v1", batch_size=widths[best],
                max_session_mib=budget, total_session_mib=memory*widths[best],
                worst_median_speedup=scores[best], hardware=report["hardware"],
                graph_sha256=report["graph_sha256"], weights_sha256=report["weights_sha256"],
                worker_sha256=report["worker_sha256"], host_sha256=report["host_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(screen(json.loads(args.report.read_bytes()), args.max_session_mib), indent=2))
