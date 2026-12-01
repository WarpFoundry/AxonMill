"""Time two existing packages on the same frozen panel and service grant."""

import argparse
import json
from pathlib import Path
import shutil

from axonmill.measure import evaluate
from axonmill.package import package_hashes
from axonmill.source import digest, link


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "run", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("paired timing requires alternating run order")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    experiment = json.loads((args.run / "experiment.json").read_text())
    manifest = args.run / "packages/base/muxrt_model.json"
    grant = json.loads(manifest.read_text())["targets"]["cuda"]
    identities, packages = {}, []
    for role, source in (("base", args.reference), ("candidate", args.candidate)):
        identities[role] = package_hashes(source)
        package = dest / role
        shutil.copytree(source, package, copy_function=link)
        manifest = package / "muxrt_model.json"
        spec = json.loads(manifest.read_text())
        spec.update(model=role, entrypoint="model:build")
        spec["targets"]["cuda"] = grant
        manifest.unlink()
        manifest.write_text(json.dumps(spec))
        packages.append(package)
    panel = dict(experiment["panels"]["confirm"], repeats=args.repeats)
    settings = dict(experiment["settings"], cache=str(dest / "cache"))
    result = evaluate(settings, *packages, panel, dest / "metrics")
    files = {name: digest(Path(dataset["path"])) for name, dataset in panel["datasets"].items()}
    speed = result["tasks"]["speed"]
    (dest / "paired.json").write_text(json.dumps(dict(parent=identities, panels=files,
                                                      speed=speed), indent=2) + "\n")
    for name, group in speed.items():
        print(name, [(m["batch_size"], m["prefill_speedup"], m["decode_speedup"]) for m in group["metrics"]])


if __name__ == "__main__":
    main()
