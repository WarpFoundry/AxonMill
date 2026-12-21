"""Offer explicitly trusted native regions and verify the resulting static deployment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from .prefix import graph_digest


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def offer(base, library, regions):
    package = base/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
    return dict(version=1, graph_sha256=graph_digest(graph), weights_sha256=sha(package/"weights.bin"),
                library_sha256=sha(library), regions=regions)


def replay(host, deployment, examples):
    requests = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", input=x),
                                  allow_nan=False)+"\n" for i, x in enumerate(examples))
    data = subprocess.check_output([host, "stream", deployment/"deploy.json", "--reuse"],
                                   input=requests, text=True, timeout=180)
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != len(examples) or any("ok" not in row for row in rows):
        raise ValueError("incomplete native replay")
    return json.dumps([row["ok"] for row in rows], sort_keys=True, allow_nan=False)


def build(host, base, output, library, regions, examples):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not isinstance(examples, list) or not examples:
        raise ValueError("expected input examples for the original and native graphs")
    plan = offer(base, library, regions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/"offer.json"
        path.write_text(json.dumps(plan, allow_nan=False))
        staged = Path(tmp)/"candidate"
        subprocess.run([host, "import", "--graph", base, staged, "--plan", path,
                        "--operator-library", library], check=True, timeout=180)
        mapping = json.loads((staged/"mapping.json").read_bytes())
        package = staged/"package"
        if (mapping.get("native_plan") != plan or sha(package/"weights.bin") != plan["weights_sha256"]
                or sha(package/"graph_ops.so") != plan["library_sha256"]
                or sha(package/"worker") != sha(base/"package/worker")):
            raise ValueError("unconfirmed native deployment or mismatched worker")
        original = replay(host, base, examples)
        if replay(host, staged, examples) != original:
            raise ValueError("native graph output mismatch")
        report = dict(version=1, examples=len(examples), host_sha256=sha(host),
                      examples_sha256=graph_digest(examples), outputs_sha256=hashlib.sha256(original.encode()).hexdigest(),
                      original_manifest_sha256=sha(base/"package/muxrt_model.json"),
                      files={f.name: sha(f) for f in package.iterdir()}, plan=plan)
        (staged/"native-check.json").write_text(json.dumps(report, indent=2)+"\n")
        staged.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("muxrt", "base", "output", "library", "regions", "examples"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.muxrt, args.base, args.output, args.library,
                           json.loads(args.regions.read_bytes()), json.loads(args.examples.read_bytes())), indent=2))
