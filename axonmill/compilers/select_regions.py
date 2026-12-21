"""Select a static BF16 deployment using disjoint screening and confirmation inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from . import external, strategies
from .prefix import graph_digest
from .select_batch import digest


def positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("invalid count, timing or memory sample")
    return n


def inspect(report):
    artifacts = report["artifacts"]
    if (report["schema"] != "static-replay-v1" or positive(report["repeats"]) < 7
            or not isinstance(report["hardware"], str) or not report["hardware"].strip()
            or len(artifacts) < 2 or any(not name.strip() for name in artifacts)):
        raise ValueError("incomplete static comparison")
    for k in ("host_sha256", "device_sha256"):
        digest(report[k])
    base = artifacts["original"]
    unique = set()
    for name, item in artifacts.items():
        positive(item["session_mib"])
        for k in ("worker_sha256", "weights_sha256", "manifest_sha256"):
            digest(item[k])
        if any(item[k] != base[k] for k in ("worker_sha256", "weights_sha256")):
            raise ValueError("mixed workers or weights")
        lib = item["library_sha256"]
        if name != "original":
            digest(lib)
        elif lib is not None:
            raise ValueError("expected a standard control")
        key = item["manifest_sha256"], lib
        if key in unique:
            raise ValueError("duplicate artifact")
        unique.add(key)

    cases = report["cases"]
    if set(cases) != {"screen", "holdout"} or min(map(len, cases.values())) < 3:
        raise ValueError("missing input panel")
    ids = [digest(i) for group in cases.values() for i in group]
    if len(set(ids)) != len(ids):
        raise ValueError("overlapping inputs")
    runs = report["runs"]
    count = len(artifacts)
    order = [r["name"] for r in runs[:count]]
    if len(runs) != 4*count or set(order) != set(artifacts) or order[0] != "original":
        raise ValueError("incomplete trials")
    scores = {}
    for index, panel in enumerate(("screen", "holdout")):
        rows = {k: [] for k in order}
        for offset, sequence in enumerate((order, order[::-1])):
            start = (index*2+offset)*count
            for i, name in enumerate(sequence):
                row = runs[start+i]
                if (row["panel"] != panel or row["name"] != name
                        or len(row["outputs"]) != len(cases[panel])
                        or len(row["latency_ns"]) != len(cases[panel])):
                    raise ValueError("incomplete cases or wrong launch order")
                for output in row["outputs"]:
                    digest(output)
                if positive(row["warmup_ns"]) < 150_000_000 or positive(row["warmup_rounds"]) < 2:
                    raise ValueError("incomplete resident warmup")
                positive(row["peak_bytes"])
                for values in row["latency_ns"]:
                    if len(values) != report["repeats"]:
                        raise ValueError("incomplete timing series")
                    for value in values:
                        positive(value)
                rows[name].append(row)
        original = rows["original"]
        if original[0]["outputs"] != original[1]["outputs"]:
            raise ValueError("unstable control")
        scores[panel] = {}
        for name, trials in rows.items():
            failures = set()
            ratios = []
            for control, trial in zip(original, trials, strict=True):
                if trial["outputs"] != control["outputs"]:
                    failures.add("output")
                if trial["peak_bytes"] > control["peak_bytes"]:
                    failures.add("peak")
                ratios.extend(median(a)/median(b) for a, b in
                              zip(control["latency_ns"], trial["latency_ns"], strict=True))
            if artifacts[name]["session_mib"] > base["session_mib"]:
                failures.add("reservation")
            if name != "original" and min(ratios) < 1.03:
                failures.add("latency")
            scores[panel][name] = dict(speedup=min(ratios), failures=sorted(failures))
    return scores


def select(report, budget, selector=strategies.speed, *, repeats=()):
    positive(budget)
    scores = inspect(report)
    artifacts = report["artifacts"]
    seen = {graph_digest(report["runs"])}
    for other in repeats:
        current = inspect(other)
        fields = ("hardware", "device_sha256", "host_sha256", "cases", "artifacts", "repeats")
        if any(report[k] != other[k] for k in fields):
            raise ValueError("incomparable replay")
        identity = graph_digest(other["runs"])
        if identity in seen:
            raise ValueError("duplicate replay")
        seen.add(identity)
        for left, right in zip(report["runs"], other["runs"], strict=True):
            if (left["name"] != right["name"] or
                    left["name"] == "original" and left["outputs"] != right["outputs"]):
                raise ValueError("different launch order or control outputs")
        for panel, rows in scores.items():
            for name, score in rows.items():
                new = current[panel][name]
                score["speedup"] = min(score["speedup"], new["speedup"])
                score["failures"] = sorted(set(score["failures"] + new["failures"]))
    eligible = [strategies.Candidate(name, artifacts[name]["session_mib"], speedup=row["speedup"])
                for name, row in scores["screen"].items() if not row["failures"]]
    chosen = strategies.choose(eligible, selector, budget)
    winner = chosen if not scores["holdout"][chosen]["failures"] else "original"
    if artifacts[winner]["session_mib"] > budget:
        raise ValueError("no confirmed deployment within budget")
    return dict(schema="graph-static-v1", selected=winner, screened=chosen,
                artifact=artifacts[winner], max_session_mib=budget, scores=scores,
                **{k: report[k] for k in ("hardware", "host_sha256", "device_sha256")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--select-with", type=Path)
    parser.add_argument("--repeat", action="append", default=[], type=Path)
    args = parser.parse_args()
    data = args.report.read_bytes()
    repeated = [p.read_bytes() for p in args.repeat]
    policy = select(json.loads(data), args.max_session_mib,
                    external.selector(args.select_with) if args.select_with else strategies.speed,
                    repeats=map(json.loads, repeated))
    policy["report_sha256"] = hashlib.sha256(data).hexdigest()
    if repeated:
        policy["repeat_sha256"] = [hashlib.sha256(row).hexdigest() for row in repeated]
    print(json.dumps(policy, indent=2, allow_nan=False))
