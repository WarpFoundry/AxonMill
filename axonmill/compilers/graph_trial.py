"""Join device measurements and greedy trace diagnostics with answer retention."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from .prefix_alignment import compare, trace
from .retention import answer_signature, screen, token, verified_capture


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
        choices = answer_signature(answers[name]["answers"])
        groups.setdefault((sequence, choices), []).append(name)

    def dominates(a, b):
        left, right = runs[a]["device_ms"], runs[b]["device_ms"]
        if not left or left.keys() != right.keys():
            raise ValueError("different prefill buckets")
        return all(left[n] <= right[n] for n in left) and any(left[n] < right[n] for n in left)

    return [dict(members=names, frontier=[b for b in names if not any(dominates(a, b) for a in names)])
            for names in groups.values()]


def local_changes(reference, report):
    """Compare to the installed engine after screen has bound both to the panel."""
    answers = answer_signature(report["answers"])
    lost, gained = [], []
    changed = 0
    scores = 0 if answers and answers[0][2] is not None else None
    for row, (key, chosen, logprob) in zip(reference["samples"], answers, strict=True):
        if key != token(row["id"]):
            raise ValueError("different local prompt order")
        previous, gold = token(row["local"]), token(row["answer"])
        if chosen != previous:
            changed += 1
            if previous == gold:
                lost.append(key)
            if chosen == gold:
                gained.append(key)
        if scores is not None:
            scores += row["local_logprob"] != logprob
    return dict(changed=changed, score_changes=scores, lost=lost, gained=gained)


def interaction(answers, names):
    """Count changes to the same prompt without using its expected answer."""
    if len(set(names)) != 4 or len(names) != 4 or not set(names) <= answers.keys():
        raise ValueError("expected distinct baseline, left, right and joint trials")
    result = dict(trials=list(names), total=0, left_changed=0, right_changed=0,
                  joint_changed=0, joint_only=0, restored=0, novel_joint_choice=0)
    columns = [answers[name]["answers"] for name in names]
    for rows in zip(*columns, strict=True):
        if len({token(r["id"]) for r in rows}) != 1:
            raise ValueError("different prompt order")
        base, left, right, joint = (token(r["token"]) for r in rows)
        result["total"] += 1
        result["left_changed"] += left != base
        result["right_changed"] += right != base
        result["joint_changed"] += joint != base
        result["joint_only"] += left == right == base and joint != base
        result["restored"] += joint == base and (left != base or right != base)
        result["novel_joint_choice"] += joint not in (base, left, right)
    return result


def shape_bounds(rows, candidates, tile):
    """Optimistic lower bounds on losses. Never construct a label-dependent router."""
    if type(tile) is not int or tile < 2 or not rows or not candidates:
        raise ValueError("expected a tile width, prompts and measured plans")
    sizes = {token(r["id"]): len(r["tokens"]) for r in rows}
    if len(sizes) != len(rows) or not all(sizes.values()):
        raise ValueError("duplicate or empty prompts")
    misses = [set(map(token, c["lost"])) for c in candidates.values()]
    if any(not m <= sizes.keys() for m in misses):
        raise ValueError("losses outside the measured panel")

    def bound(key):
        buckets = {}
        for i, length in sizes.items():
            buckets.setdefault(key(length), set()).add(i)
        counts = [min(len(group & loss) for loss in misses) for group in buckets.values()]
        return dict(groups=len(counts), infeasible_groups=sum(c > 0 for c in counts),
                    minimum_lost=sum(counts))

    def extent(n):
        return (n - 1).bit_length()

    def tail(n):
        remainder = n % tile
        return 0 if not remainder else 1 if 2 * remainder <= tile else 2

    return dict(tile=tile, plans=len(misses), unavoidable=len(set.intersection(*misses)),
                fixed=bound(lambda n: 0), power_of_two=bound(extent),
                tail=bound(tail), combined=bound(lambda n: (extent(n), tail(n))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["prompts", "questions", "source", "reference"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--interaction", nargs=4, metavar=("BASE", "LEFT", "RIGHT", "JOINT"))
    parser.add_argument("--history", type=Path, action="append", default=[], metavar="QUALITY")
    parser.add_argument("--repeat-peer", type=Path, action="append", default=[], metavar="QUALITY",
                        help="require matching live peer choices and log probabilities across graph imports")
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--preserve-local", action="store_true",
                        help="also retain correct local choices from the reference capture")
    parser.add_argument("--verify-source", type=Path, metavar="TRUSTED_PT2",
                        help="replay the frozen panel in the current offline environment before promotion")
    parser.add_argument("--coverage-tile", type=int, help="diagnose shape families without selecting plans")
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
    peer = verified_capture(read(args.reference / "quality.json"), fixture["local_source_sha256"]["tokenizer.json"])
    answers = {k: read(p / "quality.json") for k, p in dirs.items()}
    history = [path.read_bytes() for path in args.history]
    repeats = [path.read_bytes() for path in args.repeat_peer]
    live = [peer] + [verified_capture(json.loads(blob), peer["text_tokenizer_sha256"]) for blob in repeats]
    if any(item["peer"] != peer["peer"] for item in live):
        parser.error("different live peer endpoints")
    source = args.source.read_bytes()
    retention = screen(questions, json.loads(source), live, answers,
                       history=[json.loads(blob) for blob in history])
    summary = dict(retention=retention, history_sha256=[hashlib.sha256(blob).hexdigest() for blob in history])
    summary["repeat_peer_sha256"] = [hashlib.sha256(blob).hexdigest() for blob in repeats]
    if args.preserve_local:
        changes = {name: local_changes(peer, report) for name, report in answers.items()}
        summary["local_changes"] = changes
        for name, delta in changes.items():
            if delta["lost"]:
                retention["candidates"][name]["eligible"] = False
    if args.verify_source:
        from .reduction_audit import verify_source
        check = verify_source(args.verify_source, questions, source)
        summary["source_replay"] = check
        if check["changed"]:
            for candidate in retention["candidates"].values():
                candidate["eligible"] = False
    if args.coverage_tile is not None:
        summary["shape_bounds"] = shape_bounds(json.loads(questions)["rows"], retention["candidates"],
                                               args.coverage_tile)
    if args.interaction:
        summary["interaction"] = interaction(answers, args.interaction)
    eligible = {k for k, row in retention["candidates"].items() if row["eligible"]}
    if args.screen_only:
        print(json.dumps(dict(summary, ready_for_timing=sorted(eligible)), indent=2))
        raise SystemExit(0 if eligible else 1)

    traces = {k: read(p / "trace.json") for k, p in dirs.items()}
    reference = read(args.reference / "first.json")
    if peer["peer"] != reference["peer"]:
        parser.error("different timing peer")
    result = compare(raw, reference, traces)
    result.update(summary)
    for key, path in dirs.items():
        result["runs"][key]["device_ms"] = measure(fixture["samples"], traces[key], read(path / "device.json"))
    result["observed_schedules"] = schedules(traces, answers, result["runs"])
    result["ready_for_service_test"] = sorted(
        k for group in result["observed_schedules"] for k in group["frontier"] if k in eligible)
    print(json.dumps(result, indent=2))
    if not result["ready_for_service_test"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
