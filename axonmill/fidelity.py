"""Render the versioned search and confirmation sample IDs with the package tokenizer."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, quantiles
from time import monotonic

from .campaign import load, run_quality
from .controller import save
from .fullbank import configure, render_job
from .source import digest
from .profile_paths import PROFILES

SPEC = PROFILES / "fidelity-v1.json"


def prepare(root, checkpoint, directory):
    spec = load(SPEC)
    directory.mkdir(parents=True, exist_ok=True)
    sources = {
        "flat": root / "samples.jsonl",
        "agent": root / "agentic/trajectories.jsonl",
    }
    files = {
        phase: {name: directory / f"{phase}-{name}.jsonl" for name in sources}
        for phase in spec["stages"]
    }
    identity = dict(
        spec=digest(SPEC),
        inputs={k: digest(p) for k, p in sources.items()},
        rendering=[
            digest(p)
            for p in (
                root / "render.py",
                root / "agentic/replay.py",
                Path(__file__).with_name("fullbank.py"),
            )
        ],
        tokenizer={
            p.name: digest(p)
            for p in sorted(checkpoint.iterdir())
            if "tokenizer" in p.name or "template" in p.name
        },
    )
    stamp = directory / "manifest.json"
    if stamp.exists():
        receipt = load(stamp)
        if receipt["inputs"] != identity or any(
            digest(p) != receipt["panels"][phase][k]["sha256"]
            for phase, items in files.items()
            for k, p in items.items()
        ):
            raise ValueError("fidelity inputs changed; use a fresh workspace")
        return files
    configure(root, checkpoint)
    summary = {phase: {} for phase in spec["stages"]}
    for name, source in sources.items():
        selected = {
            rid for stage in spec["stages"].values() for rid in stage[name]["ids"]
        }
        parents = (
            {rid.partition("@")[0] for rid in selected} if name == "agent" else selected
        )
        rows = {}
        with source.open() as raw:
            for row in map(json.loads, raw):
                if row["id"] in parents:
                    for example in render_job((name, row), selected):
                        if "render_error" in example:
                            raise ValueError(
                                f"{example['id']}: {example['render_error']}"
                            )
                        rows[example["id"]] = example
        for phase, stage in spec["stages"].items():
            ids = stage[name]["ids"]
            if len(set(ids)) != stage[name]["count"] or not set(ids) <= rows.keys():
                raise ValueError(f"incomplete pinned {phase}/{name} sample set")
            path = files[phase][name]
            with path.open("w") as out:
                for rid in ids:
                    out.write(json.dumps(rows[rid], separators=(",", ":")) + "\n")
            summary[phase][name] = dict(
                samples=len(ids),
                positions=sum(len(rows[r]["input_ids"]) for r in ids),
                sha256=digest(path),
            )
    save(stamp, dict(inputs=identity, panels=summary))
    return files


def evaluate_panel(exp, base, candidate, files, dest):
    start = monotonic()
    run_quality(exp, base, candidate, files, dest)
    groups = defaultdict(list)
    with (dest / "scores.jsonl").open() as stream:
        for row in map(json.loads, stream):
            groups[row["bank"]].append(row["kl"])
    if set(groups) != set(files):
        raise ValueError("a fidelity bank is missing")
    values = [v for group in groups.values() for v in group]
    result = dict(
        mean_kl=mean(values),
        max_kl=max(values),
        p95_kl=quantiles(values, n=100, method="inclusive")[94],
        bank_mean_kl={k: mean(v) for k, v in groups.items()},
        measured_rows=sum(map(len, groups.values())),
    )
    summary = dest / "summary.json"
    if summary.exists():
        return {**load(summary), **result}
    result["wall_s"] = monotonic() - start
    save(summary, result)
    return result
