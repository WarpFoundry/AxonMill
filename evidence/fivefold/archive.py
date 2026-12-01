"""Export standard timings and optional all-position confirmation from a catalog run."""

import argparse
import json
from pathlib import Path

from axonmill.source import digest


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def export(run, strategy, destination, quality_dir=None):
    report = read(run / "strategy-results.json")
    experiment = read(run / "experiment.json")
    record = report["strategies"][strategy]
    measurement = run / "measurements/search" / record["recipe_id"]
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "standard.json", dict(
        strategy=strategy, source=experiment["source"], device=report["target"],
        catalog_sha256=report["catalog_sha256"], experiment_sha256=report["experiment_sha256"],
        policy=experiment["settings"]["policy"], screen=record,
        quality=read(measurement / "fidelity/summary.json"), panels=experiment["panels"]["search"],
        speed=read(measurement / "evaluation/report.json")["tasks"]["speed"],
    ))
    confirmation = quality_dir or run / "independent-quality"
    if not (confirmation / "summary.json").exists():
        return
    # Verify all-position coverage against the actual inputs, independent of
    # the length-sorted order in which the scoring worker processed each bank.
    identity = read(confirmation / "identity.json")
    screened = read(measurement / "fidelity/identity.json")
    if identity["packages"] != screened["packages"]:
        raise ValueError("confirmation evaluated a different package pair")
    summary = read(confirmation / "summary.json")
    scores = list(map(json.loads, (confirmation / "scores.jsonl").read_text().splitlines()))
    banks = {}
    for bank in ("flat", "agent"):
        panel = run / "fidelity-panels" / f"confirm-{bank}.jsonl"
        records = list(map(json.loads, panel.read_text().splitlines()))
        rows = [r for r in scores if r["bank"] == bank]
        lengths = {r["id"]: len(r["input_ids"]) for r in records}
        measured = {r["id"]: r["positions"] for r in rows}
        if lengths != measured or len(rows) != len(records) or len(lengths) != len(rows):
            raise ValueError(f"incomplete all-position coverage for {bank}")
        sha256 = digest(panel)
        if identity["files"][bank] != sha256:
            raise ValueError(f"confirmation input hash mismatch for {bank}")
        banks[bank] = dict(samples=len(rows), positions=sum(measured.values()), sha256=sha256)
    if sum(b["samples"] for b in banks.values()) != summary["measured_rows"]:
        raise ValueError("confirmation summary and score counts disagree")
    write(destination / "independent.json", dict(
        strategy=strategy, recipe_id=record["recipe_id"], banks=banks, summary=summary, scores=scores,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("strategy")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--measure-independent", action="store_true",
                        help="score the original package pair on both complete frozen confirmation banks")
    parser.add_argument("--quality-dir", type=Path, help="separate confirmation checkpoint for this candidate")
    args = parser.parse_args()
    quality_dir = args.quality_dir or args.run / "independent-quality"
    if args.measure_independent:
        from axonmill.fidelity import evaluate_panel

        run = args.run.resolve()
        recipe = read(run / "strategy-results.json")["strategies"][args.strategy]
        files = {bank: run / "fidelity-panels" / f"confirm-{bank}.jsonl" for bank in ("flat", "agent")}
        evaluate_panel(read(run / "experiment.json"), run / "packages/base",
                       run / "packages" / recipe["recipe_id"], files, quality_dir)
    export(args.run, args.strategy, args.destination, quality_dir)
