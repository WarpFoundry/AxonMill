"""Rank individual NVFP4 overlays by measured grouped forward KL on search inputs."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
from statistics import mean
from tempfile import TemporaryDirectory
import uuid

from axonmill.campaign import bench_package, load
from axonmill.controller import save
from axonmill.measure import endpoints, exchange
from axonmill.search import identity
from axonmill.source import digest


def choose(rows, limit, minimum, maximum):
    # Round robin across sources so multiple snapshots from one dataset do
    # not consume the entire calibration budget.
    sources = defaultdict(list)
    for row in rows:
        if minimum <= len(row["input_ids"]) <= maximum:
            sources[row["source"]].append(row)
    chosen = []
    while len(chosen) < limit and any(sources.values()):
        for group in sources.values():
            if group and len(chosen) < limit:
                chosen.append(group.pop(0))
    if len(chosen) != limit:
        raise ValueError("insufficient eligible search inputs")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "strategy", "catalog", "output"):
        parser.add_argument(arg, type=str if arg == "strategy" else Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--package", type=Path, help="an emitted exploratory package for the same source and strategy")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    catalog = load(args.catalog)
    stages = catalog["strategies"][args.strategy]
    recipe = [catalog["operators"][s] for s in stages]
    recipe_id = identity(recipe)
    pkg = args.package or args.run / "packages" / recipe_id
    package_recipe = load(pkg / "recipe.json")
    if package_recipe["stages"] != recipe or load(pkg / "source.json") != load(args.run / "packages/base/source.json"):
        raise ValueError("calibration package differs from the requested recipe or reference source")
    stage, = (s for s in package_recipe["bindings"] if s["module"] in ("nvfp4_overlay", "nvfp4_down"))
    names = stage["names"]
    banks, hashes = {}, {}
    for bank in ("agent", "flat"):
        panel = args.run / "fidelity-panels" / f"search-{bank}.jsonl"
        banks[bank] = choose(map(json.loads, panel.read_text().splitlines()), args.samples,
                             stage["minimum_rows"], args.max_tokens)
        hashes[bank] = digest(panel)
    if args.samples < 1 or args.max_tokens < stage["minimum_rows"]:
        raise ValueError("invalid calibration sample count or token range")
    packages = []
    for side, source in (("base", args.run / "packages/base"), ("candidate", pkg)):
        grant = load(source / "muxrt_model.json")["targets"]["cuda"]
        memory = sum(grant[key]["$device"] for key in ("resident_mib", "work_mib", "session_mib"))
        package = bench_package(source, root / side, side, memory, 1, args.max_tokens, bank=True)
        shutil.copyfile(Path(__file__).with_name("sensitivity_worker.py"), package / "sensitivity_worker.py")
        manifest = load(package / "muxrt_model.json")
        manifest["files"].append("sensitivity_worker.py")
        manifest["entrypoint"] = "sensitivity_worker:build"
        save(package / "muxrt_model.json", manifest)
        packages.append(package)
    scores = {}
    with TemporaryDirectory(dir=root) as transfer, endpoints(
        os.environ["MUXRT_BIN"], packages, os.environ["WORKER_PYTHON"], root / "cache", root,
        1000, native=True, worker_env={"AXONMILL_SCORE_TRANSFER": transfer}
    ) as socket:
        def score(variants):
            for bank, rows in banks.items():
                for row in rows:
                    payload = dict(input_ids=[row["input_ids"]])
                    def request(side, data):
                        return exchange(socket, dict(id=uuid.uuid4().hex, model=side + "-qualification",
                                                     task="bank-score", input=data))["ok"]
                    request("base", payload)
                    for label, enabled in variants.items():
                        reply = request("candidate", dict(payload, enabled=enabled))
                        if reply["positions"] != len(row["input_ids"]):
                            raise ValueError("incomplete calibration score")
                        scores.setdefault(label, {}).setdefault(bank, {})[row["id"]] = reply["sample_kl"][0]
        score({"none": [], **{name: [name] for name in names}})
        def means(label):
            return {bank: mean(values.values()) for bank, values in scores[label].items()}
        baseline = means("none")
        ranked = sorted(names, key=lambda name: max(means(name)[b] - baseline[b] for b in banks))
        sizes = sorted({n for n in (3, 6, 9, 12, 18, len(names)) if n <= len(names)})
        combos = {str(n): ranked[:n] for n in sizes}
        score(combos)
    result = dict(recipe_id=recipe_id, panels=hashes, protocol="search-only, all input positions, grouped 127+tail",
                  sample_ids={b: [r["id"] for r in rr] for b, rr in banks.items()},
                  positions={b: sum(len(r["input_ids"]) for r in rr) for b, rr in banks.items()},
                  ranked=ranked, means={label: means(label) for label in scores}, scores=scores)
    target = load(args.run / "experiment.json")["settings"]["policy"]["max_mean_kl"]
    valid = [n for n in sizes if max(means(str(n)).values()) <= target]
    result["selected"] = combos[str(max(valid))] if valid else []
    save(root / "sensitivity.json", result)
    print("baseline", baseline, "groups", {n: means(str(n)) for n in sizes}, flush=True)
    if result["selected"]:
        base_op, = [op for op in stages if catalog["operators"][op]["plugin"] == stage["module"]]
        if stage["module"] == "nvfp4_down":
            name, strategy = "calibrated-nvfp4-down", "calibrated-down-live-stack"
            fingerprint = dict(source_manifest_sha256=digest(pkg / "source.json"))
        else:
            name, strategy = "calibrated-nvfp4-overlay", "calibrated-nvfp4-prefill"
            fingerprint = dict(fp8_sha256=digest(pkg / "fp8.safetensors"))
        catalog["operators"][name] = dict(catalog["operators"][base_op], names=result["selected"], **fingerprint)
        catalog["requirements"][name] = catalog["requirements"][base_op]
        catalog["strategies"][strategy] = [name if op == base_op else op for op in stages]
        save(root / "catalog.json", catalog)


if __name__ == "__main__":
    main()
