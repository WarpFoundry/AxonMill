"""Promote a screened candidate only after measuring the complete configured banks."""

from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path
from statistics import geometric_mean, mean, quantiles

from .campaign import entries, load, run_quality
from .controller import export, measure_candidate, save
from .fullbank import render
from .fullspeed import run as run_speed
from .package import package_hashes
from .search import accepts, identity
from .source import digest
import json


def summarize_quality(files, scores):
    expected = {rid: (bank, size) for size, bank, _, rid in entries(files)}
    groups = defaultdict(list)
    values = []
    banks = defaultdict(list)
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
            banks[row["bank"]].append(kl)
            values.append(kl)
            positions += row["positions"]
    if expected or not values:
        raise ValueError(f"full-bank qualification still needs {len(expected)} samples")
    return dict(
        samples=len(values),
        positions=positions,
        mean_kl=fsum(values) / len(values),
        bank_mean_kl={k: mean(v) for k, v in banks.items()},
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
    import fcntl

    bank.mkdir(parents=True, exist_ok=True)
    with (work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inputs = {name: digest(work / name) for name in ("experiment.json", "result.json", "trials.json")}
        prior = bank / "release.json"
        if output.exists() and prior.is_file():
            old = load(prior)
            if old.get("output") == str(output) and old.get("run_sha256") == inputs:
                if package_hashes(output) != old.get("package_sha256"):
                    raise ValueError("published package differs from its release receipt")
                return old

        experiment = load(work / "experiment.json")
        result = load(work / "result.json")
        settings = experiment["settings"]

        def prepare_bank():
            render(Path(settings["rsi"]), work / "packages/base/checkpoint", bank,
                   settings.get("render_workers", 4))

        receipt = qualify_candidates(work, output, bank, experiment, result, prepare_bank)
        # A missing or failed trial can be retried. Do not freeze an incomplete fallback.
        if receipt["qualified"] or (not result["search_winner"] and
                result["search_stop"] in ("catalog_exhausted", "neighborhood_exhausted") and
                not any(t.get("eligible") or "error" in t for t in load(work / "trials.json").values())):
            receipt["run_sha256"] = inputs
            save(prior, receipt)
        return receipt


def qualify_candidates(work, output, bank, experiment, result, prepare_bank=None):
    """Share the rendered data, but keep each recipe's scores and timings separate."""
    settings = experiment["settings"]
    base = work / "packages/base"
    files = {k: bank / (k + ".jsonl") for k in ("flat", "agent")}
    first = result["search_winner"]
    trials = load(work / "trials.json")
    confirmations = result.get("confirmations")
    alternatives = sorted(
        (
            row
            for k, row in trials.items()
            if row["eligible"]
            and row["recipe"] != first
            and (confirmations is None or confirmations.get(k, {}).get("eligible"))
        ),
        key=lambda row: (
            -(
                row["metrics"]
                if confirmations is None
                else confirmations[identity(row["recipe"])]["metrics"]
            )["objective"],
            identity(row["recipe"]),
        ),
    )
    attempts = []
    finalists = []
    receipt = dict(
        model=result.get("model"),
        qualified=False,
        release_recipe=[],
        attempted=result.get("attempted"),
        search_stop=result.get("search_stop"),
        stage="confirmation",
        output=str(output),
    )
    for recipe in [first, *(row["recipe"] for row in alternatives)]:
        if not recipe:
            continue
        key = identity(recipe)
        candidate = work / "packages" / key
        case = bank if recipe == first else bank / "alternatives" / key
        case.mkdir(parents=True, exist_ok=True)
        if recipe == first:
            confirmed = result["qualified"]
        elif confirmations is not None:
            confirmed = confirmations[key]["eligible"]
        else:
            confirmed = confirm_alternative(work, experiment, result, base, candidate)
        attempt = dict(candidate=key, status="rejected_at_confirmation")
        attempts.append(attempt)
        if not confirmed:
            continue
        speed = measure_throughput(experiment, base, candidate, case)
        objective = min(speed["rates"].values(), default=0)
        assessment = {
            **receipt,
            "stage": "throughput",
            "speed": speed,
            "evaluated_recipe": recipe,
            "policy": result["policy"],
        }
        save(case / "assessment.json", assessment)
        if (
            not speed["complete"]
            or not speed["rates"]
            or speed["worst_shape_speedup"] < result["policy"].get("shape_floor", 1)
            or objective < result["policy"].get("min_speedup", 1.01)
        ):
            attempt["status"] = "rejected_at_throughput"
            receipt = assessment
            continue
        attempt.update(status="throughput_passed", objective=objective)
        finalists.append((objective, key, recipe, candidate, case, attempt))

    finalists.sort(key=lambda row: (-row[0], row[1]))
    for _, _, recipe, candidate, case, attempt in finalists:
        if prepare_bank is not None:
            prepare_bank()
            prepare_bank = None
        run_quality(experiment, base, candidate, files, case / "quality-results")
        receipt = assess_recipe(result, settings, case, files, recipe, True, output)
        save(case / "assessment.json", receipt)
        attempt["status"] = (
            "qualified" if receipt["qualified"] else "rejected_at_full_bank"
        )
        if receipt["qualified"]:
            break
    receipt["qualification_attempts"] = attempts
    receipt["throughput_ranking"] = [
        dict(recipe_id=key, objective=objective) for objective, key, *_ in finalists
    ]
    package = (
        work / "packages" / identity(receipt["release_recipe"])
        if receipt["qualified"]
        else base
    )
    return write_release(package, output, bank, receipt)


def measure_throughput(experiment, base, candidate, case):
    settings = experiment["settings"]
    batches = settings.get("qualification_batches", [1, 4, 8, 16, 32, 64])
    cap = settings.get("qualification_output_tokens", 17)
    roles = {"base": base, "candidate": candidate}
    speed_dir = case / "speed-results"
    run_speed(experiment, roles, speed_dir, batches, cap)
    larger = settings.get("capacity_recheck_mib")
    names = load(Path(settings["rsi"]) / "evaluation.example.json")["speed"]["datasets"]
    if larger is not None and larger > settings.get("throughput_grant_mib", 13824):
        failed = {
            (name, batch)
            for name in names
            for batch in batches
            if any(
                not load(speed_dir / side / (name + f"-b{batch}.json"))["complete"]
                for side in roles
            )
        }
        if failed:
            recheck = {
                **experiment,
                "settings": {**settings, "throughput_grant_mib": larger},
            }
            run_speed(recheck, roles, case / "speed-headroom", batches, cap, failed)
    return summarize_speed(
        speed_dir,
        names,
        batches,
        settings.get("required_batches", [1, 4, 8, 16]),
        case / "speed-headroom",
    )


def confirm_alternative(work, experiment, result, base, candidate):
    files = None
    if experiment["settings"].get("fidelity_panel"):
        from .fidelity import prepare

        files = prepare(
            Path(experiment["settings"]["rsi"]),
            base / "checkpoint",
            work / "fidelity-panels",
        )
    observed = measure_candidate(
        work, experiment, base, candidate, candidate.name, "confirm", files
    )
    return accepts(observed, result["calibration"]["confirmation"], result["policy"])


def finalize(result, settings, base, candidate, bank, output):
    """Finalize a single, explicitly selected recipe from existing measured evidence."""
    files = {k: bank / (k + ".jsonl") for k in ("flat", "agent")}
    receipt = assess_recipe(
        result,
        settings,
        bank,
        files,
        result["search_winner"],
        result["qualified"],
        output,
    )
    return write_release(
        candidate if receipt["qualified"] else base, output, bank, receipt
    )


def assess_recipe(result, settings, bank, files, recipe, confirmed, output):
    root = Path(settings["rsi"])
    batches = settings.get("qualification_batches", [1, 4, 8, 16, 32, 64])
    required = settings.get("required_batches", [1, 4, 8, 16])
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
        confirmed
        and speed["complete"]
        and accepts(
            {
                **quality,
                "rates": speed["rates"],
                "worst_shape_speedup": speed["worst_shape_speedup"],
            },
            result["calibration"]["confirmation"],
            policy,
        )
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
        evaluated_recipe=recipe,
        release_recipe=recipe if passed else [],
        output=str(output),
    )
    return receipt


def write_release(package, output, bank, receipt):
    prior = bank / "release.json"
    if output.exists() and prior.exists():
        old = load(prior)
        if all(old.get(k) == v for k, v in receipt.items()) and package_hashes(output) == old.get("package_sha256"):
            return old
    export(package, output, receipt)
    save(prior, receipt)
    return receipt
