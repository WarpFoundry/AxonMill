"""Filter native graph candidates before timing, retaining positives across peer runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def token(value):
    if type(value) is not int or value < 0:
        raise ValueError("invalid token or question ID")
    return value


def screen(raw, source, peers, candidates, diagnostics=()):
    labels = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    rows = labels["rows"]
    ids = [token(row["id"]) for row in rows]
    gold = {row["id"]: token(labels["letters"][row["answer"]]) for row in rows}
    if not ids or len(gold) != len(ids) or not peers or not candidates:
        raise ValueError("expected unique questions, references and candidates")

    def align(report, field):
        if report["panel_sha256"] != digest or [token(r["id"]) for r in report[field]] != ids:
            raise ValueError("panel or question order mismatch")
        return report[field]

    required = {r["id"] for r in align(source, "samples") if token(r["token"]) == gold[r["id"]]}
    observed = {key: set() for key in ids}
    for report in peers:
        if report["mode"] != "quality" or report["peer"] == "self":
            raise ValueError("expected independent peer answers")
        for row in align(report, "samples"):
            if token(row["answer"]) != gold[row["id"]]:
                raise ValueError("different correct answer")
            observed[row["id"]].add(token(row["peer"]))

    # Failed probes are negative evidence only. A diagnostic cannot supply
    # a complete reference or make a candidate eligible for publication.
    for log in diagnostics:
        if not log.strip():
            raise ValueError("empty order diagnostic")
        for line in log.splitlines():
            match = re.fullmatch(r"question (\d+) local (\d+) -> (\d+) peer (\d+) -> (\d+)", line)
            if not match:
                raise ValueError("invalid order diagnostic")
            key, _, _, first, reverse = map(int, match.groups())
            if key not in gold:
                raise ValueError("unknown question")
            observed[key].update((first, reverse))

    required.update(key for key in ids if gold[key] in observed[key])
    unstable = [key for key in ids if len(observed[key]) > 1]
    results = {}
    for name, report in candidates.items():
        if report["orders"] != ["forward", "reverse"] or report["tokenizer"] != labels["tokenizer"]:
            raise ValueError("missing reverse run or different tokenizer")
        answers = align(report, "answers")
        correct, invalid = set(), []
        for q, row in zip(rows, answers, strict=True):
            key, chosen = row["id"], token(row["token"])
            options = {labels["letters"][chr(65+i)] for i in range(q["choices"])}
            if gold[key] not in options:
                raise ValueError("answer outside choices")
            if chosen not in options:
                invalid.append(key)
            if chosen == gold[key]:
                correct.add(key)
        lost = sorted(required - correct)
        results[name] = dict(correct=len(correct), lost=lost, invalid=invalid,
                             eligible=not (lost or invalid or unstable or diagnostics))
    return dict(panel_sha256=digest, required=len(required), unstable_peer=unstable,
                failed_probes=bool(diagnostics), candidates=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("--peer", type=Path, action="append", required=True)
    cli.add_argument("--order-errors", type=Path, action="append", default=[])
    cli.add_argument("--candidate", nargs=2, action="append", required=True, metavar=("NAME", "REPORT"))
    args = cli.parse_args()
    reports = {name: json.loads(Path(path).read_bytes()) for name, path in args.candidate}
    if len(reports) != len(args.candidate):
        cli.error("duplicate candidate name")
    result = screen(args.panel.read_bytes(), json.loads(args.source.read_bytes()),
                    [json.loads(p.read_bytes()) for p in args.peer], reports,
                    [p.read_text() for p in args.order_errors])
    print(json.dumps(result, indent=2))
    if not any(row["eligible"] for row in result["candidates"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
