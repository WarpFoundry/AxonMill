"""Screen a single-stream decoder plan on separate first-ID and next-16 timings."""
import argparse
import json
from pathlib import Path

from .select_batch import digest, paired_metrics


def tokens(values, count, vocab):
    if (not isinstance(values, list) or len(values) != count
            or any(type(i) is not int or not 0 <= i < vocab for i in values)):
        raise ValueError("invalid generated IDs")


def measure(report):
    if report["task"] != "decoder-plan-comparison":
        raise ValueError("expected a fixed-worker decoder plan comparison")
    if not isinstance(report["hardware"], str) or not report["hardware"].strip():
        raise ValueError("missing hardware")
    for key in ("host_sha256", "sdk_sha256", "logical_sha256"):
        digest(report[key])
    worker = digest(report["files_sha256"]["worker"])
    digest(report["files_sha256"]["weights.bin"])
    if report["workers_sha256"] != dict(baseline=worker, candidate=worker):
        raise ValueError("different decoder workers")
    plans = [digest(value) for value in report["plans_sha256"]]
    memory = report["session_mib"]
    if (len(plans) != 2 or plans[0] == plans[1] or len(memory) != 2
            or any(type(m) is not int or m < 1 for m in memory)):
        raise ValueError("invalid plan identities or reservations")
    diag = report["diagnostic"]
    vocab = diag["width"]
    if type(vocab) is not int or vocab < 8:
        raise ValueError("invalid diagnostic vocabulary")
    tokens(diag["ids"], 2, vocab)
    digest(diag["logits_sha256"])
    metrics = {}
    for key, panel in report["reports"].items():
        length = int(key)
        if str(length) != key or not 1 <= length <= vocab:
            raise ValueError("invalid prompt length")
        tokens(panel["ids"], 17, vocab)
        digest(panel["top8_sha256"])
        samples = panel["samples"]
        if len(samples) != 48:
            raise ValueError("expected 24 measured pairs")
        orders, rows = [], [[], []]
        for pair in range(24):
            order = [pair % 2, 1-pair % 2]
            for i, sample in zip(order, samples[2*pair:2*pair+2], strict=True):
                if (type(sample["pair"]) is not int or sample["pair"] != pair
                        or sample["mode"] != ("baseline", "candidate")[i]):
                    raise ValueError("invalid paired decoder order")
                rows[i].append(sample)
            orders.append(order)
        metrics[key] = {}
        for phase, field in (("prefill", "first_ms"), ("decode", "next16_ms")):
            values = [[row[field] for row in group] for group in rows]
            gain, wins = paired_metrics(values, orders, 2)[1]
            metrics[key][phase] = dict(speedup=gain, wins=wins, pairs=len(orders))
    if (len(metrics) < 2 or type(diag["positions"]) is not int
            or diag["positions"] != 1+min(16, max(map(int, metrics)))):
        raise ValueError("incomplete decoder diagnostics or panel")
    return metrics


def select(screen, holdout, budget, *, additional=()):
    if type(budget) is not int or budget < 1:
        raise ValueError("invalid session budget")
    metrics = measure(screen)
    for panel in (holdout, *additional):
        extra = measure(panel)
        if metrics.keys() & extra.keys():
            raise ValueError("overlapping validation lengths")
        for key in ("hardware", "host_sha256", "sdk_sha256", "logical_sha256", "files_sha256",
                    "plans_sha256", "session_mib", "physical_nodes"):
            if screen[key] != panel[key]:
                raise ValueError(f"changed {key} across decoder panels")
        if screen["diagnostic"]["width"] != panel["diagnostic"]["width"]:
            raise ValueError("different vocabularies")
        metrics.update(extra)
    passed = all(m["speedup"] > 1 and m["wins"]*2 > m["pairs"]
                 for panel in metrics.values() for m in panel.values())
    memory = screen["session_mib"]
    best = int(passed and memory[1] <= budget)
    if memory[best] > budget:
        raise ValueError("no qualified decoder plan within budget")
    return dict(schema="graph-plan-v1", batch_size=1, max_session_mib=budget,
                total_session_mib=memory[best], graph_sha256=screen["plans_sha256"][best],
                hardware=screen["hardware"], host_sha256=screen["host_sha256"],
                worker_sha256=screen["files_sha256"]["worker"],
                weights_sha256=screen["files_sha256"]["weights.bin"],
                selected="candidate" if best else "control", candidate_metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("additional", nargs="*", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(select(json.loads(args.screen.read_bytes()), json.loads(args.holdout.read_bytes()),
                                args.max_session_mib, additional=[json.loads(p.read_bytes())
                                for p in args.additional]), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
