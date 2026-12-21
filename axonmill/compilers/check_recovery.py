"""Verify loss, backoff, resource release and fresh requests after a decoder worker exit."""
import argparse
import json
import math
from pathlib import Path

from .check_resident import check_package
from .resident_graphs import compare, positive, read, tokens


def verify(binding, package, record):
    tasks = package["tasks"]
    elapsed = record["recovery_ms"]
    if (record["tasks"] != tasks or record["hardware"] != binding["hardware"]
            or record["length"] != binding["length"] or record["token_start"] != binding["token_start"]
            or binding["decode"] != 16 or record["changed_worker"] is not True
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0):
        raise ValueError("wrong recovery workload or process")
    before, gap, after = record["observed_mib"]
    if (positive(before) > package["reserved_mib"] or type(gap) is not int or gap != 0
            or positive(after) > before):
        raise ValueError("missing CUDA release or increased memory after restart")
    states = record["states"]
    for row, name, count in zip(states, ("busy", "backoff", "unloaded", "ready"), (2, 0, 0, 0), strict=True):
        if (row["state"] != name or row["bound_sessions"] != count or row["acknowledged_sessions"] != count
                or any(type(row[k]) is not int for k in ("bound_sessions", "acknowledged_sessions"))):
            raise ValueError("unexpected state or live sessions")
    delay = positive(states[1]["recovery"]["retry_after_ms"])
    if (states[0]["recovery"] is not None or states[-1]["recovery"] is not None
            or positive(states[1]["recovery"]["consecutive_failures"]) != 1
            or states[2]["recovery"] != dict(consecutive_failures=1, retry_after_ms=0)
            or elapsed+1 < delay):
        raise ValueError("invalid restart sequence")
    for task, failure in zip(tasks, record["failures"], strict=True):
        retry = positive(failure["retry_after_ms"])
        if failure["kind"] != "worker_failure" or failure["task"] != task or retry > delay:
            raise ValueError("missing worker failure or early admission")
        delay = retry
    last = 0
    for phase in ("before", "after"):
        replies = record[phase]
        if set(replies) != set(tasks):
            raise ValueError("incomplete pair")
        turns = set()
        for task, key in zip(tasks, "ab", strict=True):
            ref = binding["models"][key]
            ids, steps = replies[task]["ids"], replies[task]["turns"]
            tokens(ids, 17, ref["vocab"])
            if (ids != ref["ids"] or len(steps) != 17 or steps != sorted(set(steps))
                    or any(positive(t) <= last for t in steps) or turns.intersection(steps)):
                raise ValueError("changed tokens or reused service turns")
            turns.update(steps)
        first, second = (replies[t]["turns"] for t in tasks)
        if max(first[0], second[0]) >= min(first[-1], second[-1]):
            raise ValueError("no interleaved service")
        last = max(turns)
    return dict(package, recovery_ms=elapsed, observed_mib=record["observed_mib"],
                matched_tokens=68, failed_sessions=len(tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plain", "reduced", "group", "record"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    binding = compare(read(args.plain), read(args.reduced))["binding"]
    record = read(args.record)
    package = check_package(binding, args.group, record)
    print(json.dumps(verify(binding, package, record), indent=2, allow_nan=False))
