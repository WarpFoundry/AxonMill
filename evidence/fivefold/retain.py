"""Archive a scored candidate and replay a recorded service request from an empty cache."""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from axonmill.measure import endpoints, exchange
from axonmill.package import package_hashes
from axonmill.source import digest, link
from .archive import read, write


def recorded_request(run, measurement, fixture):
    datasets = read(run / "experiment.json")["panels"]["search"]["datasets"]
    rows = []
    for data in datasets.values():
        path = Path(data["path"])
        for row in map(json.loads, path.read_text().splitlines()):
            rows.append((row, path))
    (request, path), = [(row, path) for row, path in rows if row["id"] == fixture]
    n = len(request["input_ids"])
    # Window records identify the singleton input by length; reject ambiguous fixtures.
    if any(len(row["input_ids"]) == n and row["input_ids"] != request["input_ids"] for row, _ in rows):
        raise ValueError("another speed fixture has the same length")
    windows = map(json.loads, (measurement / "speed-windows.jsonl").read_text().splitlines())
    tokens, = {tuple(w["token_ids"][0]) for w in windows if w["role"] == "candidate" and w["input_tokens"] == [n]}
    return request, digest(path), list(tokens)


def retain(run, strategy, exact, sealed, destination, fixture, calibrations):
    record = read(run / "strategy-results.json")["strategies"][strategy]
    recipe = record["recipe_id"]
    measurement = run / "measurements/search" / recipe
    source = run / "packages" / recipe
    if (exact["packages"] != sealed["sealed_package_hashes"]
            or exact["packages"] != read(measurement / "speed-inputs.json")["packages"]
            or package_hashes(source) != exact["packages"]["candidate"]):
        raise ValueError("exact scoring, service timing and local package differ")
    threshold = read(run / "experiment.json")["settings"]["policy"]["max_mean_kl"]
    if set(exact["banks"]) != {"flat", "agent"} or any(not v["mean_exact"] <= threshold for v in exact["banks"].values()):
        raise ValueError("candidate did not meet both bank-mean KL limits")
    ids = read(measurement / "instances.json")["instances"]
    artifact, = [name.split("@")[1] for name in ids if name.startswith(recipe + "@")]
    expected = exact["packages"]["candidate"]
    request, panel_hash, tokens = recorded_request(run, measurement, fixture)
    destination.mkdir(parents=True, exist_ok=True)
    saved = destination / artifact
    data = {digest(p): p for p in calibrations}
    required = {s["sha256"] for s in record["recipe"] if "calibration" in s}
    if data and set(data) != required:
        raise ValueError("supplied calibration files differ from the measured recipe")
    with TemporaryDirectory(dir=destination, prefix=".retain-") as tmp:
        staged = Path(tmp) / artifact
        package = saved if saved.exists() else staged
        if package == staged:
            for name in expected:
                src, dst = source / name, staged / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.stat().st_size >= 16 * 1024**2:
                    link(src, dst)
                else:
                    shutil.copy2(src, dst)
        if package_hashes(package) != expected:
            raise ValueError("archived file hashes differ from the scored package")
        with TemporaryDirectory(prefix="axonmill-install-") as work:
            work = Path(work)
            with endpoints(os.environ["MUXRT_BIN"], [package], os.environ["WORKER_PYTHON"],
                           work / "cache", work, 1000, native=True) as sock:
                result = exchange(sock, dict(id="retained-candidate", model=recipe, task="rsi-generate",
                                  input=dict(input_ids=[request["input_ids"]], output_tokens=len(tokens))))["ok"]
        if result["token_ids"] != [tokens] or result["cached_input_tokens"] != [0]:
            raise ValueError("fresh service replay does not match the recorded generation")
        for sha, calibration in data.items():
            dest = destination / "calibration" / (sha + ".safetensors")
            if not dest.exists():
                temp = Path(tmp) / sha
                link(calibration, temp)
                if digest(temp) != sha:
                    raise ValueError("archived calibration changed")
                dest.parent.mkdir(exist_ok=True)
                temp.replace(dest)
            elif digest(dest) != sha:
                raise ValueError("archived calibration changed")
        if package == staged:
            staged.rename(saved)
    return dict(artifact=artifact, manifest_sha256=digest(saved / "muxrt_model.json"), files=len(expected),
                calibration_sha256=sorted(data), installed_from_fresh_cache=True, fixture=fixture,
                panel_sha256=panel_hash, output=result, reference_token_ids=tokens)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("strategy")
    for key in ("exact", "sealed", "destination", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--fixture", required=True)
    p.add_argument("--calibration", type=Path, action="append", default=[])
    a = p.parse_args()
    write(a.output, retain(a.run, a.strategy, read(a.exact), read(a.sealed),
                           a.destination, a.fixture, a.calibration))
