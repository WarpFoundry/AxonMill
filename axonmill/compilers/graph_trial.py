"""Join device measurements and greedy trace diagnostics with answer retention."""
import argparse
import json
from pathlib import Path
from statistics import median

from .prefix_alignment import compare, trace
from .retention import screen, token


def measure(prompts, run, device):
    if run["panel_sha256"] != device["source_sha256"]:
        raise ValueError("device panel mismatch")
    groups = {}
    for sample, trace, point in zip(prompts, run["samples"], device["samples"], strict=True):
        if (token(point["case"]) != trace["case"] or token(point["length"]) != trace["length"]
                or type(point["warmup"]) is not bool or point["warmup"] is not sample["warmup"]
                or token(point["id"]) != trace["local"]["ids"][0] or not token(point["stream_ns"])):
            raise ValueError("device measurement differs from greedy replay")
        group = groups.setdefault(point["length"], [])
        if not point["warmup"]:
            group.append(point["stream_ns"])
    if not groups or not all(groups.values()):
        raise ValueError("empty timing bucket")
    return {length: median(times) / 1e6 for length, times in groups.items()}


def schedules(traces, answers, runs):
    """Keep timing comparisons within the same observed numerical result."""
    groups = {}
    for name, report in traces.items():
        sequence = tuple(tuple(trace(row, "local")) for row in report["samples"])
        choices = tuple((token(row["id"]), token(row["token"])) for row in answers[name]["answers"])
        groups.setdefault((sequence, choices), []).append(name)

    def dominates(a, b):
        left, right = runs[a]["device_ms"], runs[b]["device_ms"]
        if not left or left.keys() != right.keys():
            raise ValueError("different prefill buckets")
        return all(left[n] <= right[n] for n in left) and any(left[n] < right[n] for n in left)

    return [dict(members=names, frontier=[b for b in names if not any(dominates(a, b) for a in names)])
            for names in groups.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["prompts", "questions", "source", "reference"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("trials", type=Path, nargs="+")
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_bytes())

    dirs = {p.name: p for p in args.trials}
    if len(dirs) != len(args.trials):
        parser.error("duplicate trial name")
    raw = args.prompts.read_bytes()
    fixture = json.loads(raw)
    questions = args.questions.read_bytes()
    if json.loads(questions)["tokenizer"] != fixture["local_source_sha256"]["tokenizer.json"]:
        parser.error("tokenizers differ")
    traces = {k: read(p / "trace.json") for k, p in dirs.items()}
    reference = read(args.reference / "first.json")
    peer = read(args.reference / "quality.json")
    if peer["peer"] != reference["peer"] or peer["greedy_verified"] is not True:
        parser.error("different peer or unverified sampling")
    result = compare(raw, reference, traces)
    answers = {k: read(p / "quality.json") for k, p in dirs.items()}
    result["retention"] = screen(questions, read(args.source), [peer], answers)
    for key, path in dirs.items():
        result["runs"][key]["device_ms"] = measure(fixture["samples"], traces[key], read(path / "device.json"))
    result["observed_schedules"] = schedules(traces, answers, result["runs"])
    print(json.dumps(result, indent=2))
    if not any(row["eligible"] for row in result["retention"]["candidates"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
