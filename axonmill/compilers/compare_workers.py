"""Audit matched forward replays with reversed worker order at fixed width."""
import argparse
import json
from pathlib import Path

from .select_batch import digest, paired_metrics, verify_bindings


def compare(first, reverse):
    fields = ("graph_sha256", "weights_sha256", "host_sha256", "diagnostic_sha256")
    for key in fields:
        if digest(first[key]) != reverse[key]:
            raise ValueError(f"changed {key}")
    workers = [digest(value) for value in first["workers_sha256"]]
    if len(workers) != 2 or workers[0] == workers[1] or reverse["workers_sha256"] != workers[::-1]:
        raise ValueError("expected two different workers in opposite order")
    width = first["widths"][0]
    memory = first["session_mib"]
    hardware = first["hardware"]
    if (type(width) is not int or not 2 <= width <= 8 or type(memory) is not int or memory <= 0
            or not isinstance(hardware, str) or not hardware.strip()):
        raise ValueError("invalid replay environment")
    results = []
    workloads = set()
    for panel, report in enumerate((first, reverse)):
        if (report["task"] != "forward-worker-comparison" or report["hardware"] != hardware
                or type(report["session_mib"]) is not int or report["session_mib"] != memory
                or report["widths"] != [width, width] or any(type(w) is not int for w in report["widths"])):
            raise ValueError("changed worker comparison environment")
        traces = report["shared_requests"]
        if len(traces) != 2 or any(set(t) != {"prefill", "decode"} or
                any(type(v) is not int or not 2 <= v <= width for v in t.values()) for t in traces):
            raise ValueError("missing phase coverage")
        verify_bindings(report)
        for ops in report["operator_widths"]:
            if (ops.keys() != first["operator_widths"][0].keys()
                    or {key.partition(".")[0] for key in ops} != {"prefill", "decode"}
                    or any(not key.partition(".")[2] or type(value) is not int for key, value in ops.items())):
                raise ValueError("missing operator coverage")
        trials = report["trials"]
        if len(trials) != len(first["trials"]):
            raise ValueError("different burst count")
        for i, trial in enumerate(trials):
            lengths, count = trial["prompt_lengths"], trial["generated"]
            if (not isinstance(lengths, list) or not lengths or type(count) is not int or count < 2
                    or any(type(n) is not int or n <= 0 for n in lengths)):
                raise ValueError("invalid burst")
            identity = dict(prompt_lengths=lengths, generated=count, output_sha256=digest(trial["output_sha256"]))
            if not panel:
                workloads.add((tuple(lengths), count))
                results.append(dict(**identity, measurements=[]))
            elif any(results[i][k] != v for k, v in identity.items()):
                raise ValueError("changed workload or output")
            orders = trial["orders"]
            if len(orders) % 2 or any(order != [j%2, 1-j%2] or any(type(x) is not int for x in order)
                                      for j, order in enumerate(orders)):
                raise ValueError("expected alternating pairs")
            samples = trial["burst_ms"]
            if panel:
                samples = samples[::-1]
                orders = [[1-j for j in order] for order in orders]
            gain, wins = paired_metrics(samples, orders, 2)[1]
            results[i]["measurements"].append(dict(speedup=gain, wins=wins, pairs=len(orders)))
    if len(workloads) < 2:
        raise ValueError("need two distinct workloads")
    improved = all(m["speedup"] > 1 and m["wins"]*2 > m["pairs"]
                   for row in results for m in row["measurements"])
    return dict(**{k: first[k] for k in fields}, hardware=hardware, workers_sha256=workers,
                width=width, session_mib=memory, repeated_improvement=improved, trials=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("reverse", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.first.read_bytes()), json.loads(args.reverse.read_bytes())),
                     indent=2, allow_nan=False))
