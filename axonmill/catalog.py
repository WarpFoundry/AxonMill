"""Plan independently reusable transforms against one checkpoint and CUDA target."""

import json
import os
import re
from pathlib import Path
import subprocess

from .search import identity
from .source import digest

PROFILES = Path(__file__).resolve().parents[1] / "profiles"
DEFAULT = PROFILES / "strategy-catalog.json"
REPLAY = PROFILES / "replay-catalog.json"


def cuda_target(device):
    query = [
        "nvidia-smi",
        "--query-gpu=uuid,name,driver_version,compute_cap,memory.total",
        "--format=csv,noheader,nounits",
    ]
    if device is None:
        device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    raw = subprocess.check_output([*query, "-i", str(device)], text=True).strip()
    uuid, name, driver, cc, memory = [s.strip() for s in raw.split(",")]
    return dict(
        backend="cuda",
        uuid=uuid,
        name=name,
        driver=driver,
        compute_cap=cc,
        memory_mib=int(memory),
    )


def headers(checkpoint):
    fields = {}
    for p in sorted(checkpoint.glob("*.safetensors")):
        with p.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= min(100_000_000, p.stat().st_size - 8):
                raise ValueError(f"invalid safetensors header in {p.name}")
            header = json.loads(f.read(n))
        fields.update({k: v["dtype"] for k, v in header.items() if k != "__metadata__"})
    return fields


def plan(source, target, spec, include_pruning=False, only=None, check_tools=False):
    catalog = json.loads(spec.read_text())
    if spec.resolve() == DEFAULT:
        curated = list(catalog["strategies"])
        requested = only or (curated + ["prune-16"] if include_pruning else curated)
        if set(requested) - set(curated):
            replay = plan(source, target, REPLAY, include_pruning, requested, check_tools)
            replay["strategies"] = {name: replay["strategies"][name] for name in requested}
            return replay
    if catalog["version"] != 1:
        raise ValueError("unsupported optimization catalog version")
    known = set(catalog["strategies"]) | set(catalog.get("reference_only", {}))
    if only and set(only) - known:
        raise ValueError(f"unknown catalog strategies: {sorted(set(only) - known)}")
    info = json.loads((source / "source.json").read_text())
    code = (source / info.get("architecture_path", "architecture.py")).read_text()
    fields = headers(source / "checkpoint")
    gates = [v for k, v in fields.items() if k.endswith(".mlp.gate_proj.weight")]
    disabled = catalog.get("optional", {}).get("pruning", [])
    rows = {}
    for name, ops in catalog["strategies"].items():
        reasons = []
        unavailable = []
        recipe = [catalog["operators"][op] for op in ops]
        for op in ops:
            req = catalog.get("requirements", {}).get(op, {})
            if (arch := req.get("architecture")) and info.get("architecture") != arch:
                reasons.append(f"{op} requires {arch}")
            if check_tools and req.get("tool") == "nvcc":
                toolkit = os.environ.get("CUDA_HOME")
                if not toolkit or not (Path(toolkit) / "bin/nvcc").is_file():
                    unavailable.append(f"{op} needs CUDA_HOME with bin/nvcc")
            if (pattern := req.get("weight_pattern")) and not any(
                re.fullmatch(pattern, k) for k in fields
            ):
                reasons.append(f"{op} has no matching weight for {pattern}")
            if check_tools and (compiler := catalog["operators"][op].get("compiler")):
                for var in ("CUDA_HOME", f"AXONMILL_{compiler.upper()}_PYTHON"):
                    if not os.environ.get(var) or not Path(os.environ[var]).exists():
                        unavailable.append(f"{op} needs {var}")
            if (suffix := req.get("weight_suffix")) and not any(
                k.endswith(suffix) for k in fields
            ):
                reasons.append(f"{op} requires a weight ending in {suffix}")
            if (marker := req.get("source_contains")) and marker not in code:
                reasons.append(f"{op} requires {marker} in the model implementation")
            if (dtype := req.get("gate_dtype")) and set(gates) != {dtype}:
                reasons.append(f"{op} requires {dtype} gate weights")
            if (majors := req.get("compute_major")) and int(
                target["compute_cap"].split(".")[0]
            ) not in majors:
                reasons.append(
                    f"{op} requires GPU compute capability major in {majors}"
                )
            if int(target["compute_cap"].replace(".", "")) < req.get("minimum_cc", 0):
                reasons.append(f"{op} requires compute capability {req['minimum_cc']}")
        if only and name not in only:
            status = "not_selected"
        elif set(ops).intersection(disabled) and not include_pruning:
            status = "disabled_by_policy"
        else:
            status = (
                "inapplicable"
                if reasons
                else "dependency_unavailable"
                if unavailable
                else "pending"
            )
        rows[name] = dict(
            status=status,
            reasons=reasons + unavailable,
            recipe=recipe,
            recipe_id=identity(recipe),
        )
    for name, why in catalog.get("reference_only", {}).items():
        rows[name] = dict(status="reference_only", reasons=[why])
    return dict(
        catalog_sha256=digest(spec),
        source_revision=info["hub_revision"],
        model=info["hub"],
        target=target,
        strategies=rows,
    )


def proposals(incumbent, evaluated, settings):
    rows = settings["catalog_plan"]["strategies"]
    order = settings.get("hardware_profile", {}).get("order", rows)
    ordered = (rows[name] for name in order)
    return [
        r["recipe"]
        for r in ordered
        if r["status"] == "pending" and r["recipe_id"] not in evaluated
    ]


def record(work, trials, result=None):
    from .controller import save

    exp = json.loads((work / "experiment.json").read_text())
    plan = exp["settings"]["catalog_plan"]
    rows = {}
    for name, definition in plan["strategies"].items():
        row = dict(definition)
        trial = trials.get(row.get("recipe_id"))
        if trial is not None:
            row.update(trial)
            if "error" in trial:
                row["status"] = "failed"
            elif trial["eligible"]:
                row["status"] = "screen_passed"
            elif any(
                v > exp["settings"]["policy"]["max_mean_kl"]
                for v in trial["metrics"].get("bank_mean_kl", {}).values()
            ):
                row["status"] = "quality_rejected"
            else:
                row["status"] = "screen_rejected"
        confirmation = (result or {}).get("confirmations", {}).get(row.get("recipe_id"))
        if confirmation:
            row["confirmation"] = confirmation
            row["status"] = (
                "confirmation_failed"
                if "error" in confirmation
                else "confirmed"
                if confirmation["eligible"]
                else "confirmation_rejected"
            )
        rows[name] = row
    ranked = sorted(
        (n for n, r in rows.items() if r.get("eligible")),
        key=lambda n: (-rows[n]["metrics"]["objective"], n),
    )
    confirmed = sorted(
        (n for n, r in rows.items() if r.get("confirmation", {}).get("eligible")),
        key=lambda n: (-rows[n]["confirmation"]["metrics"]["objective"], n),
    )
    release = (result or {}).get("release", {})
    for attempt in release.get("qualification_attempts", []):
        for row in rows.values():
            if row.get("recipe_id") == attempt["candidate"]:
                row["release_status"] = attempt["status"]
    save(
        work / "strategy-results.json",
        dict(
            model=plan["model"],
            source_revision=plan["source_revision"],
            weights_sha256=exp["source"]["weights_sha256"],
            target=plan["target"],
            catalog_sha256=plan["catalog_sha256"],
            experiment_sha256=digest(work / "experiment.json"),
            strategies=rows,
            screen_ranking=ranked,
            confirmed_ranking=confirmed,
            protocol=exp["settings"]["policy"],
            result=result,
        ),
    )


def extend(spec, workspace):
    """Include every observed recipe from an optimizer run in a new catalog."""
    catalog = json.loads(spec.read_text())
    existing = {
        identity([catalog["operators"][key] for key in names])
        for names in catalog["strategies"].values()
    }
    for expected, trial in json.loads((workspace / "trials.json").read_text()).items():
        recipe = trial["recipe"]
        if identity(recipe) != expected:
            raise ValueError(f"trial recipe digest mismatch for {expected}")
        if expected in existing or not recipe:
            continue
        ops = []
        for stage in recipe:
            label = next(
                (key for key, value in catalog["operators"].items() if value == stage),
                None,
            )
            if label is None:
                label = f"op-{identity([stage])}"
                catalog["operators"][label] = stage
                if stage.get("mode") == "prune":
                    catalog.setdefault("optional", {}).setdefault("pruning", []).append(
                        label
                    )
            ops.append(label)
        catalog["strategies"][f"recipe-{expected}"] = ops
        existing.add(expected)
    return catalog
