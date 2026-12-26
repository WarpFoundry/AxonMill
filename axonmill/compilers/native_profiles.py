"""Build and exercise equivalent native MuxRT layouts on the target GPU."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

from .artifacts import sha


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def expand(manifest, deployment, caps):
    """Only restrict existing layout offers. The worker owns implementation and costs."""
    target = manifest["targets"]["cuda"]
    require(manifest["abi"] == 1 and isinstance(target, dict) and "profile" not in target
            and "generate" in manifest["tasks"] and target.get("native_worker") == "worker"
            and target.get("opening_timing_input", {}).get("generate") == "/input_ids"
            and "speculative_decoding" not in target, "expected one native unbatched decoder target")
    options = target["worker_options"]
    offers = options["muxrt_resident_layouts"]
    require(isinstance(offers, list) and offers and "muxrt_resident_layout" not in options
            and all(type(o["extra_mib"]) is int and o["extra_mib"] >= 0 for o in offers),
            "expected unresolved resident layout offers")
    require(len(deployment["models"]) == 1, "expected one imported model")
    require(all(type(n) is int and n > 0 for n in caps) and len(set(caps)) == len(caps),
            "caps must be distinct positive integers")
    profiles = {}
    for name, allowed in [("base", [])] + [
        (f"cap-{n}", [o for o in offers if o["extra_mib"] <= n]) for n in sorted(caps)
    ] + [("wide", offers)]:
        require(allowed not in profiles.values(), f"redundant layout cap at {name}")
        profiles[name] = allowed
    targets = []
    for name, allowed in profiles.items():
        candidate = deepcopy(target)
        candidate["profile"] = name
        candidate.setdefault("service_timing_budget", {})["generate"] = "/max_new_tokens"
        worker = candidate["worker_options"]
        if allowed:
            worker["muxrt_resident_layouts"] = allowed
        else:
            del worker["muxrt_resident_layouts"]
        targets.append(candidate)
    manifest["targets"]["cuda"] = targets
    deployment["models"] = [dict(deployment["models"][0], profile=name) for name in profiles]
    return profiles


def validate_plans(catalog, profiles, model):
    plans = catalog["plans"]
    require(plans and len(plans) == len(profiles) and {p["profile"] for p in plans} == set(profiles),
            "some profiles did not resolve")
    reference = plans[0]
    device, = reference["compute"]
    resident = sum(p["resident_mib"].get(device, 0) for p in plans)
    scratch = max(sum(p[key].get(device, 0) for key in ("session_mib", "work_mib")) for p in plans)
    require(resident + scratch <= catalog["devices"][device],
            "profiles exceed device capacity, reduce the profile count or use --single")
    selected = {}
    for p in plans:
        name = p["profile"]
        layout = p["options"].get("muxrt_resident_layout")
        require(p["model"] == model and len(p["compute"]) == 1 and
                all(p[k] == reference[k] for k in ("compute", "release", "context", "state_spec"))
                and p.get("service_timing_budget", {}).get("generate") == "/max_new_tokens",
                "incompatible plans or outdated MuxRT host")
        require((layout is None if name == "base" else layout in {o["id"] for o in profiles[name]})
                and layout not in selected.values(), f"no distinct eligible layout for {name}")
        selected[name] = layout
    return {p["profile"]: p["id"] for p in plans}, selected


def requests(panel, context, budget):
    require(0 < budget < context, "invalid token budget")
    samples = panel["samples"]
    require(isinstance(samples, list) and samples, "empty probe panel")
    for sample in samples:
        ids = sample["prompt"]
        require(isinstance(ids, list) and ids and len(ids) + budget <= context and
                all(type(i) is int and i >= 0 for i in ids), "invalid prompt token IDs or length")
        yield dict(input_ids=ids, max_new_tokens=budget, temperature=0, top_k=1)


def probe(host, deployment, env, model, plans, inputs, calibration):
    """Compare serialized responses and measure only warm completions."""
    panel = []
    with subprocess.Popen([host, "run", deployment], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as runtime:
        try:
            serial = 0
            for data in inputs:
                costs = {name: [] for name in plans}
                reference = None
                # One warmup, five samples per plan, then one normal unpinned request.
                for step in range(6 * len(plans) + 1):
                    serial += 1
                    request = dict(id=str(serial), model=model, task="generate", input=data)
                    if step < 6 * len(plans):
                        name = list(plans)[step % len(plans)]
                        request["plan"] = plans[name]
                    line = json.dumps(request) + "\n"
                    if calibration and "plan" in request:
                        calibration.write(line)
                    runtime.stdin.write(line)
                    runtime.stdin.flush()
                    reply = json.loads(runtime.stdout.readline())
                    require(reply["id"] == request["id"] and "ok" in reply and
                            reply["plan"] in plans.values() and
                            reply["plan"] == request.get("plan", reply["plan"]),
                            "failed request or unexpected plan")
                    ids = reply["ok"]["token_ids"]
                    require(isinstance(ids, list) and 0 < len(ids) <= data["max_new_tokens"]
                            and all(type(i) is int and i >= 0 for i in ids), "invalid output IDs")
                    if reference is None:
                        reference = ids
                    require(ids == reference, f"output mismatch on request {serial}")
                    ms = reply["work_ms"]
                    require(type(ms) in (float, int) and 0 < ms < float("inf"), "invalid timing")
                    if "plan" in request and step >= len(plans):
                        costs[name].append(ms)
                medians = {key: median(times) for key, times in costs.items()}
                chosen = next(k for k in plans if plans[k] == reply["plan"])
                require(medians[chosen] <= min(medians.values()) + .001,
                        "automatic routing missed the calibrated minimum")
                panel.append(dict(input_tokens=len(data["input_ids"]), generated=len(reference),
                                  ids_sha256=hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
                                  work_ms=costs, median_ms=medians, chosen=chosen))
            runtime.stdin.close()
            require(runtime.wait() == 0, "runtime failed during shutdown")
        finally:
            if runtime.poll() is None:
                runtime.stdin.close()
    return panel


def single_choice(runs):
    """Only switch away from base for a no-regression panel winner."""
    merged = []
    for samples in zip(*runs.values(), strict=True):
        require(len({s["ids_sha256"] for s in samples}) == 1,
                "output mismatch across sequential plans")
        row = {k: samples[0][k] for k in ("input_tokens", "generated", "ids_sha256")}
        for field in ("median_ms", "work_ms"):
            row[field] = {name: sample[field][name] for name, sample in zip(runs, samples)}
        merged.append(row)
    eligible = [name for name in runs if all(
        s["median_ms"][name] <= s["median_ms"]["base"] for s in merged)]
    winner = min(eligible, key=lambda name: sum(s["median_ms"][name] for s in merged))
    return winner, merged


def sequential(host, deployment, config, env, profiles, model, inputs):
    """Resolve and run each placement alone when both sets of weights cannot fit."""
    runs, layouts = {}, {}
    previous = None
    for row in config["models"]:
        name = row["profile"]
        write(deployment, dict(config, models=[row]))
        catalog = json.loads(subprocess.check_output([host, "resolve", deployment], env=env))
        plans, selected = validate_plans(catalog, {name: profiles[name]}, model)
        plan = catalog["plans"][0]
        require(previous is None or all(plan[k] == previous[k]
                for k in ("compute", "release", "context", "state_spec")),
                "incompatible sequential plans")
        require(selected[name] not in layouts.values(), "sequential profiles resolved identically")
        layouts.update(selected)
        runs[name] = probe(host, deployment, env, model, plans, inputs, None)
        previous = plan
    winner, results = single_choice(runs)
    write(deployment, dict(config, models=[r for r in config["models"] if r["profile"] == winner]))
    return previous, layouts, results, winner


def build(args):
    dest = args.output.absolute()
    require(not os.path.lexists(dest), "output already exists")
    inputs = list(requests(json.loads(args.panel.read_text()), args.context, args.tokens))
    host = args.muxrt.resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".profiles-") as scratch:
        root = Path(scratch)
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"), MUXRT_LOCAL_STORAGE="reference",
                   MUXRT_TIMING_CACHE="0")
        out = root / "bundle"
        subprocess.run([host, "import", args.checkpoint.resolve(strict=True), out,
                        "--context-tokens", str(args.context), "--max-sessions", "1"],
                       env=env, stdout=subprocess.DEVNULL, check=True)
        deployment = out / "deploy.json"
        package = out / "package"
        manifest = package / "muxrt_model.json"
        spec, config = (json.loads(p.read_text()) for p in (manifest, deployment))
        profiles = expand(spec, config, args.cap_mib)
        write(manifest, spec)
        write(deployment, config)
        if not args.reference:
            for path in package.rglob("*"):
                if path.is_symlink():
                    src = path.resolve(strict=True)
                    require(src.is_file(), "only file references can be bundled")
                    path.unlink()
                    shutil.copyfile(src, path)
        winner = None
        if args.single:
            plan, layouts, results, winner = sequential(
                host, deployment, config, env, profiles, spec["model"], inputs)
        else:
            catalog = json.loads(subprocess.check_output([host, "resolve", deployment], env=env))
            plans, layouts = validate_plans(catalog, profiles, spec["model"])
            plan = catalog["plans"][0]
            if args.emit_calibration:
                with (out / "calibration.jsonl").open("w") as f:
                    results = probe(host, deployment, env, spec["model"], plans, inputs, f)
            else:
                results = probe(host, deployment, env, spec["model"], plans, inputs, None)
        report = dict(model=spec["model"], layouts=layouts, reference=args.reference,
                      budget=args.tokens, samples=results, single_profile=winner,
                      release={k: v["sha256"] for k, v in plan["release"].items()},
                      host_sha256=sha(host))
        write(out / "profiles.json", report)
        require(not os.path.lexists(dest), "output already exists")
        out.rename(dest)
        return report


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--muxrt", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path, help="JSON samples with prompt token arrays")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--cap-mib", type=int, action="append", default=[],
                        help="also test a resident layout capped at this many extra MiB")
    parser.add_argument("--reference", action="store_true", help="keep absolute local file links")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--single", action="store_true",
                      help="measure one plan at a time and deploy one panel winner")
    mode.add_argument("--emit-calibration", action="store_true",
                        help="save pinned requests including input token IDs for this device")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build(args)))
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
