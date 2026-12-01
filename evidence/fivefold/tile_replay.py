"""Rebind only the measured tile table of an existing routed package for a paired comparison."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from axonmill.package import package_hashes
from axonmill.search import identity
from axonmill.source import link


def create(source, catalog, strategy, output):
    spec = json.loads(catalog.read_text())
    stages = [spec["operators"][key] for key in spec["strategies"][strategy]]
    recipe = json.loads((source / "recipe.json").read_text())
    routes, = [stage["b12x"] for stage in stages if stage["plugin"] == "mxfp8" and "b12x" in stage]
    original, = [stage for stage in recipe["stages"] if stage.get("plugin") == "mxfp8" and "b12x" in stage]
    original["b12x"] = routes
    if stages != recipe["stages"]:
        raise ValueError("the strategies differ outside the measured tile table")
    binding, = [b for b in recipe["bindings"] if b["module"] == "mxfp8" and "b12x" in b]
    binding["b12x"] = routes
    output.parent.mkdir(exist_ok=True,parents=True)
    if output.exists():
        raise FileExistsError(output)
    hashes = package_hashes(source)
    with TemporaryDirectory(dir=output.parent) as tmp:
        package = Path(tmp) / "package"
        for name in hashes:
            if name not in ("recipe.json","muxrt_model.json"):
                link(source / name, package / name)
        (package / "recipe.json").write_text(json.dumps(recipe,indent=2))
        manifest = json.loads((source/"muxrt_model.json").read_text())
        manifest["model"] = identity(stages)
        (package/"muxrt_model.json").write_text(json.dumps(manifest,indent=2)+"\n")
        package.rename(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("catalog",type=Path)
    p.add_argument("strategy")
    p.add_argument("output",type=Path)
    a=p.parse_args()
    create(a.source,a.catalog,a.strategy,a.output)
