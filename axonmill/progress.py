"""Read live measurement coverage without loading a model or waiting for its workers."""

import json
from pathlib import Path


def progress(root):
    root = Path(root)
    rendered = {}
    for name in ("flat", "agent"):
        path = root / (name + ".jsonl")
        if path.exists():
            with path.open("rb") as f:
                rendered[name] = sum(1 for _ in f)
    results = {}
    for name in ("quick-results", "quality-results"):
        path = root / name / "scores.jsonl"
        if not path.exists():
            continue
        total = positions = 0
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                total += 1
                positions += row["positions"]
        results[name] = dict(measured_samples=total, positions=positions)
    speeds = {}
    for side in ("base", "candidate"):
        for path in sorted((root / "speed-results" / side).glob("*-b*.json")):
            row = json.loads(path.read_text())
            name = row["dataset"]
            entry = speeds.setdefault(side, {}).setdefault(
                name,
                dict(
                    expected_samples=row["expected"],
                    complete_batches=[],
                    failed_batches={},
                ),
            )
            if row["complete"] and row["measured"] == row["expected"]:
                entry["complete_batches"].append(row["batch"])
            else:
                entry["failed_batches"][row["batch"]] = row["error"]
        for entry in speeds.get(side, {}).values():
            entry["complete_batches"].sort()
    return dict(
        rendered=rendered,
        quality=results,
        speed=speeds,
        published=(root / "release.json").exists(),
    )
