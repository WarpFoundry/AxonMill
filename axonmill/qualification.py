"""Promote a screened candidate only after measuring the complete configured banks."""

from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path
from statistics import geometric_mean, mean, quantiles

from .campaign import entries, load, run_quality
from .controller import export, save
from .fullbank import render
from .fullspeed import run as run_speed
from .search import DEFAULT_MAX_MEAN_KL, identity
from .source import digest
import json


def summarize_quality(files, scores):
    expected = {rid: (bank, size) for size, bank, _, rid in entries(files)}
    groups = defaultdict(list)
    values = []
    positions = 0
    with scores.open() as stream:
        for line in stream:
            row = json.loads(line)
            rid = row["id"]
            if expected.pop(rid, None) != (row["bank"], row["positions"]):
                raise ValueError(f"unexpected sample or position count for {rid}")
            kl = row["kl"]
            if not isfinite(kl) or kl < 0:
                raise ValueError(f"invalid sample KL for {rid}")
            groups[row["bank"] + "/" + row.get("source", row["domain"])].append(kl)
            values.append(kl)
            positions += row["positions"]
    if expected or not values:
        raise ValueError(f"full-bank qualification still needs {len(expected)} samples")
    return dict(
        samples=len(values),
        positions=positions,
        mean_kl=fsum(values) / len(values),
        p95_kl=quantiles(values, n=100, method="inclusive")[94]
        if len(values) > 1
        else values[0],
        max_kl=max(values),
        by_source={
            k: dict(samples=len(v), mean_kl=mean(v)) for k, v in sorted(groups.items())
        },
    )


def summarize_speed(directory, names, batches, required, capacity_recheck=None):
    rows = []
    all_measured = True
    for name in names:
        for batch in batches:
            root = directory
            filename = name + f"-b{batch}.json"
            if capacity_recheck and all(
                (capacity_recheck / side / filename).is_file()
                for side in ("base", "candidate")
            ):
                root = capacity_recheck
            base, candidate = [
                load(root / side / filename) for side in ("base", "candidate")
            ]
            full = all(
                r["complete"] and r["measured"] == r["expected"]
                for r in (base, candidate)
            )
            if full:
                ids = lambda r: [k for wave in r["waves"] for k in wave["ids"]]
                if (
                    ids(base) != ids(candidate)
                    or len(set(ids(base))) != base["expected"]
                ):
                    raise ValueError(
                        f"unaligned throughput IDs for {name} at batch {batch}"
                    )
            row = dict(
                dataset=name,
                batch=batch,
                complete=full,
                expected=base["expected"],
                grant_mib=base.get("fixed_grant_mib", 13824),
                base_measured=base["measured"],
                candidate_measured=candidate["measured"],
            )
            if full:
                for phase in ("prefill", "decode"):
                    key = phase + "_tok_s"
                    row[phase] = dict(
                        base=base["metrics"][key],
                        candidate=candidate["metrics"][key],
                        speedup=candidate["metrics"][key] / base["metrics"][key],
                    )
            else:
                row["errors"] = [r["error"] for r in (base, candidate)]
                capacity = lambda value: any(
                    term in (value or "").lower()
                    for term in ("memory exhausted", "out of memory", "outofmemory")
                )
                if capacity(base["error"]) and capacity(candidate["error"]):
                    row["status"] = "both_exceeded_device_capacity"
                elif capacity(base["error"]) and candidate["complete"]:
                    row["status"] = "candidate_only_capacity"
                elif batch in required:
                    all_measured = False
            rows.append(row)
    completed = [r for r in rows if r["complete"] and r["batch"] in required]
    all_measured = all_measured and {r["dataset"] for r in completed} == set(names)
    rates = (
        {
            phase: geometric_mean(r[phase]["speedup"] for r in completed)
            for phase in ("prefill", "decode")
        }
        if completed
        else {}
    )
    worst = min((r[p]["speedup"] for r in completed for p in rates), default=0)
    operating_points = {}
    for name in names:
        feasible = [r for r in rows if r["dataset"] == name and r["complete"]]
        if feasible:
            operating_points[name] = {}
            for phase in ("prefill", "decode"):
                best = max(feasible, key=lambda r: r[phase]["candidate"])
                operating_points[name][phase] = dict(
                    batch=best["batch"], tokens_per_second=best[phase]["candidate"]
                )
    return dict(
        complete=all_measured,
        rates=rates,
        worst_shape_speedup=worst,
        candidate_operating_points=operating_points,
        panels=rows,
    )


def publish(work, output, bank):
    experiment = load(work / "experiment.json")
    result = load(work / "result.json")
    settings = experiment["settings"]
    root = Path(settings["rsi"])
    base = work / "packages/base"
    candidate = (
        work / "packages" / identity(result["search_winner"])
        if result["search_winner"]
        else base
    )
    bank.mkdir(parents=True, exist_ok=True)
    render(root, base / "checkpoint", bank, settings.get("render_workers", 4))
    files = {k: bank / (k + ".jsonl") for k in ("flat", "agent")}
    batches = settings.get("qualification_batches", [1, 4, 8, 16, 32, 64])
    run_speed(
        experiment,
        {"base": base, "candidate": candidate},
        bank / "speed-results",
        batches,
        settings.get("qualification_output_tokens", 17),
    )
    run_quality(experiment, base, candidate, files, bank / "quality-results")
    return finalize(result, settings, base, candidate, bank, output)


def finalize(result, settings, base, candidate, bank, output):
    root = Path(settings["rsi"])
    batches = settings.get("qualification_batches", [1, 4, 8, 16, 32, 64])
    required = settings.get("required_batches", [1, 4, 8, 16])
    files = {k: bank / (k + ".jsonl") for k in ("flat", "agent")}
    quality = summarize_quality(files, bank / "quality-results/scores.jsonl")
    from .coverage import named_panels, panel_quality

    with (bank / "quality-results/scores.jsonl").open() as records:
        quality["panels"] = panel_quality(
            named_panels(root), {r["id"]: r["kl"] for r in map(json.loads, records)}
        )
    speed = summarize_speed(
        bank / "speed-results",
        load(root / "evaluation.example.json")["speed"]["datasets"],
        batches,
        required,
        bank / "speed-headroom",
    )
    policy = result["policy"]
    passed = bool(
        result["qualified"]
        and speed["complete"]
        and quality["mean_kl"] <= policy.get("max_mean_kl", DEFAULT_MAX_MEAN_KL)
        and speed["worst_shape_speedup"] >= policy.get("shape_floor", 1)
        and min(speed["rates"].values(), default=0) >= policy.get("min_speedup", 1.01)
    )
    receipt = dict(
        model=result["model"],
        qualified=passed,
        stage="full-bank",
        attempted=result["attempted"],
        search_stop=result["search_stop"],
        quality=quality,
        speed=speed,
        policy=policy,
        release_recipe=result["search_winner"] if passed else [],
        output=str(output),
    )
    prior = bank / "release.json"
    if output.exists() and prior.exists():
        old = load(prior)
        if all(old.get(k) == v for k, v in receipt.items()) and all(
            digest(output / k) == sha for k, sha in old["package_sha256"].items()
        ):
            return old
    export(candidate if passed else base, output, receipt)
    save(prior, receipt)
    return receipt
