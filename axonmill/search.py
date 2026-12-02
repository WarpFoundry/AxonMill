"""Default finite local search and a replaceable proposal policy."""

import hashlib
import json
import math
from statistics import geometric_mean


DEFAULT_MAX_MEAN_KL = 0.005


def identity(stages):
    return hashlib.sha256(
        json.dumps(stages, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def propose(incumbent, evaluated, settings):
    """Explore single edits first, then add or replace an operator on the winning recipe."""
    space = settings["moves"]
    proposals = {}
    for move in space:
        if move in incumbent:
            continue
        slot = lambda s: s.get("kind", s["plugin"])
        stages = [s for s in incumbent if slot(s) != slot(move)] + [move]
        # Bind changes to physical weights before wrappers and graphs.
        priority = {"weights": 0, "swiglu": 1, "projections": 1, "norm": 2, "graphs": 3}
        stages.sort(key=lambda s: priority.get(slot(s), 2))
        if any(s.get("kind") == "projections" for s in stages) and any(
            s["plugin"] == "swiglu" or s.get("mode") == "int8" for s in stages
        ):
            continue
        key = identity(stages)
        if key not in evaluated:
            proposals[key] = stages
    return list(proposals.values())


def speed_metrics(report):
    rows = {
        (name, row["batch_size"]): row
        for name, section in report["tasks"]["speed"].items()
        for row in section["metrics"]
    }
    rates = {
        p: geometric_mean(row[p + "_speedup"] for row in rows.values())
        for p in ("prefill", "decode")
    }
    if not all(math.isfinite(rate) for rate in rates.values()):
        raise ValueError("nonfinite throughput")
    return dict(
        rates=rates,
        worst_shape_speedup=min(
            r[p + "_speedup"] for r in rows.values() for p in rates
        ),
        objective=min(rates.values()),
    )


def metrics(report, fidelity=None):
    q = fidelity or report["tasks"]["quality"]["quality"]["metrics"]
    if not all(math.isfinite(q[key]) for key in ("mean_kl", "max_kl", "p95_kl")):
        raise ValueError("nonfinite fidelity")
    return {
        **speed_metrics(report),
        **{key: q[key] for key in ("mean_kl", "max_kl", "p95_kl", "bank_mean_kl") if key in q},
    }


def speed_passes(current, policy):
    return (current["worst_shape_speedup"] >= policy.get("shape_floor", 1)
            and min(current["rates"].values()) >= policy.get("min_speedup", 1.01))


def accepts(current, baseline, policy):
    return (
        "mean_kl" in current
        and current["mean_kl"] <= policy.get("max_mean_kl", DEFAULT_MAX_MEAN_KL)
        and all(
            v <= policy.get("max_mean_kl", DEFAULT_MAX_MEAN_KL)
            for v in current.get("bank_mean_kl", {}).values()
        )
        and (
            "max_sample_kl" not in policy
            or current["max_kl"] <= policy["max_sample_kl"]
        )
        and speed_passes(current, policy)
    )


def seeded_neighborhood(incumbent, evaluated, settings):
    """Seed measured standalone methods, then vary one compatible lowering at a time."""
    library = settings["recipes"]
    seeds = [[library[key] for key in sequence] for sequence in settings["seeds"]]
    if not evaluated:
        return seeds
    trials = []
    for name in settings["neighbors"]:
        move = library[name]
        if move in incumbent:
            stages = [s for s in incumbent if s != move]
        else:
            stages = [*incumbent, move]
        if not stages or identity(stages) in evaluated:
            continue
        grouped = any(s.get("kind") == "projections" for s in stages)
        if grouped and any(
            s["plugin"] == "swiglu"
            or (s.get("mode") in ("fp8", "int8") or s["plugin"] == "torchao")
            for s in stages
        ):
            continue
        if any(s["plugin"] == "swiglu" for s in stages) and any(
            (s.get("mode") in ("fp8", "int8") or s["plugin"] == "torchao")
            for s in stages
        ):
            continue
        trials.append(stages)
    return trials
