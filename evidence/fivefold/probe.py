"""Independent, provisional paired screen. The catalog release command remains the qualification gate."""

import argparse
from collections import defaultdict
import json
from math import exp, log
import os
from pathlib import Path
import shutil
from statistics import mean, median
from tempfile import TemporaryDirectory
import uuid

from axonmill.measure import endpoints, exchange
from axonmill.package import emit, package_hashes
from axonmill.source import digest, link

parser = argparse.ArgumentParser()
for key in ("source", "panel_root", "catalog", "strategy", "output"):
    parser.add_argument(key, type=str if key == "strategy" else Path)
parser.add_argument("--stage", choices=("search", "confirm"), default="search")
parser.add_argument("--samples-per-bank", type=int, default=8)
parser.add_argument("--sealed", action="store_true", help="replay the exact package pair from the supplied catalog run")
args = parser.parse_args()
if args.samples_per_bank < 1:
    parser.error("--samples-per-bank must be positive")
spec = json.loads(args.catalog.read_text())
recipe = [spec["operators"][k] for k in spec["strategies"][args.strategy]]
args.output.mkdir(parents=True, exist_ok=False)
# Use the catalog run's measured, fixed grant for both sides of the replay.
reference_manifest = args.panel_root / "packages/base/muxrt_model.json"
grant = json.loads(reference_manifest.read_text())["targets"]["cuda"]
packages = []
sealed_packages = {}
parent_hashes = {}
context_limit = 8192
excluded = defaultdict(list)
if args.sealed:
    record = json.loads((args.panel_root / "strategy-results.json").read_text())["strategies"][args.strategy]
    if record["recipe"] != recipe:
        raise ValueError("the current catalog recipe differs from the one in the measured run")
    sealed_packages = {"base": reference_manifest.parent,
                       "candidate": args.panel_root / "packages" / record["recipe_id"]}
    source = json.loads((args.source / "source.json").read_text())
    for role, package in sealed_packages.items():
        if json.loads((package / "source.json").read_text()) != source:
            raise ValueError("sealed package belongs to a different model source")
        parent_hashes[role] = package_hashes(package)
        target = json.loads((package / "muxrt_model.json").read_text())["targets"]["cuda"]
        context_limit = min(context_limit, target["context"])
for name, steps in (("base", []), ("candidate", recipe)):
    path = args.output / name
    if args.sealed:
        shutil.copytree(sealed_packages[name], path, copy_function=link)
    else:
        emit(args.source, path, name, steps, context=8192, max_batch=4, budgets=grant, attention="auto")
    helper = Path(__file__).resolve().parents[1] / "gdn-decode-study/cached_worker.py"
    shutil.copyfile(helper, path / "cached_worker.py")
    manifest = path / "muxrt_model.json"
    data = json.loads(manifest.read_text())
    data["files"].append("cached_worker.py")
    data.update(model=name, entrypoint="cached_worker:build")
    manifest.unlink()
    manifest.write_text(json.dumps(data))
    packages.append(path)


def inputs(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def request(sock, name, task, data):
    return exchange(sock, dict(id=uuid.uuid4().hex, model=name, task=task, input=data))[
        "ok"
    ]


speed = defaultdict(list)
quality = defaultdict(list)
rows = []
fixture_hashes = {}
with (
    TemporaryDirectory(dir=args.output) as temp,
    endpoints(
        os.environ["MUXRT_BIN"],
        packages,
        os.environ["WORKER_PYTHON"],
        args.output / "cache",
        args.output,
        1000,
        native=True,
        worker_env={"AXON_STUDY_TRANSFER": temp},
    ) as sock,
):
    for panel in ("short", "long"):
        file = args.panel_root / "panels" / f"{args.stage}-{panel}.jsonl"
        fixture_hashes[file.name] = digest(file)
        prompts = inputs(file)
        for batch in (1, 4):
            for repeat in range(5):
                ids = [
                    prompts[(i + repeat) % len(prompts)]["input_ids"]
                    for i in range(batch)
                ]
                pair = {}
                for name in (
                    ("base", "candidate") if repeat % 2 == 0 else ("candidate", "base")
                ):
                    pair[name] = request(
                        sock,
                        name,
                        "rsi-generate",
                        dict(input_ids=ids, output_tokens=17),
                    )
                phases = {
                    p: [pair[n][p + "_s"] for n in ("base", "candidate")]
                    for p in ("prefill", "decode")
                }
                rows.append(
                    dict(panel=panel, batch=batch, repeat=repeat, phase_seconds=phases)
                )
                if repeat:
                    for phase, (before, after) in phases.items():
                        speed[f"{panel}/b{batch}/{phase}"].append(before / after)
    for bank in ("flat", "agent"):
        file = args.panel_root / "fidelity-panels" / f"{args.stage}-{bank}.jsonl"
        fixture_hashes[file.name] = digest(file)
        for row in inputs(file):
            if len(quality[bank]) == args.samples_per_bank:
                break
            start, end = row["target_token_span"]
            start = max(2, start)
            end = min(start + 8, end)
            if end > context_limit:
                excluded[bank].append(dict(id=row["id"], required=end))
                continue
            data = dict(
                input_ids=row["input_ids"][:end], target_token_span=[start, end]
            )
            for side in ("base", "candidate"):
                result = request(sock, side, "rsi-score", dict(**data, side=side))
            quality[bank].append(
                dict(
                    id=row["id"],
                    positions=result["positions"],
                    mean_kl=mean(result["kl"]),
                )
            )
        if len(quality[bank]) != args.samples_per_bank:
            raise ValueError(f"insufficient {bank} records within the package context of {context_limit}")
medians = {k: median(v) for k, v in speed.items()}
summary = dict(
    strategy=args.strategy,
    stage=args.stage,
    recipe=recipe,
    source=json.loads((args.source / "source.json").read_text()),
    reference="BF16 auto attention",
    kind="provisional, full-vocabulary cached decode sample",
    fixture_hashes=fixture_hashes,
    packages={p.name: package_hashes(p) for p in packages},
    device=next(
        iter(json.loads((args.output / "instances.json").read_text())["instances"])
    ).split("@")[-1],
    muxrt_sha256=digest(Path(os.environ["MUXRT_BIN"])),
    phase_ratios=medians,
    speedup={
        phase: exp(mean(log(v) for k, v in medians.items() if k.endswith("/" + phase)))
        for phase in ("prefill", "decode")
    },
    bank_mean_kl={k: mean(r["mean_kl"] for r in v) for k, v in quality.items()},
    scores=quality,
    trials=rows,
)
if args.sealed:
    summary["sealed_package_hashes"] = parent_hashes
    summary["cached_panel_selection"] = dict(context=context_limit, excluded=dict(excluded),
                                              requested_per_bank=args.samples_per_bank)
(args.output / "screen.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary["speedup"], summary["bank_mean_kl"], flush=True)
