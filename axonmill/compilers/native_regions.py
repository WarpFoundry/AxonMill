"""Offer explicitly trusted native regions and verify the resulting matrix deployment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from .operators import checked_rows
from .prefix import graph_digest
from .regions import discover
from .strategies import load


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def iteration_coverage(graph, examples):
    if "max_iterations" not in graph:
        return []
    limit = graph["max_iterations"]
    counts = [case.get("iterations") for case in examples]
    if (type(limit) is not int or not 2 <= limit < 2**32
            or any(type(n) is not int or not 1 <= n <= limit for n in counts)
            or 1 not in counts or max(counts) < 2):
        raise ValueError("expected one-step and multi-step examples within iteration bounds")
    return sorted(set(counts))


def row_coverage(graph, examples):
    """Validate the boundaries independently of the provider's pattern matching."""
    if "row_range" not in graph:
        return None
    low, high = graph["row_range"]
    width = graph["nodes"][0]["shape"][1]
    sizes = set()
    for case in examples:
        values = case.get("values") if isinstance(case, dict) else None
        if not isinstance(values, list) or len(values) % width or not low <= len(values)//width <= high:
            raise ValueError("example outside graph row range")
        sizes.add(len(values)//width)
    return checked_rows((low, high), sizes)


def offer(base, library, regions, *, providers=()):
    if (regions is None and not providers) or (regions is not None and providers):
        raise ValueError("choose explicit regions or providers")
    package = base/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
    identity = sha(library)
    protected = {f"n{i}" for i, node in enumerate(graph["nodes"]) if node["op"] == "native"}
    if protected and sha(package/"graph_ops.so") != identity:
        raise ValueError("existing native calls require the same library")
    if protected and regions and any(protected.intersection(area["nodes"]) for area in regions):
        raise ValueError("cannot replace an existing native call")
    if providers:
        regions = discover(graph, providers)
    return dict(version=1, graph_sha256=graph_digest(graph), weights_sha256=sha(package/"weights.bin"),
                library_sha256=identity, regions=regions)


def replay(host, deployment, examples):
    requests = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", input=x),
                                  allow_nan=False)+"\n" for i, x in enumerate(examples))
    data = subprocess.check_output([host, "stream", deployment/"deploy.json", "--reuse"],
                                   input=requests, text=True, timeout=180)
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != len(examples) or any("ok" not in row for row in rows):
        raise ValueError("incomplete native replay")
    return json.dumps([row["ok"] for row in rows], sort_keys=True, allow_nan=False)


def build(host, base, output, library, regions, examples, *, providers=()):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not isinstance(examples, list) or not examples:
        raise ValueError("expected input examples for the original and native graphs")
    manifest = json.loads((base/"package/muxrt_model.json").read_bytes())
    target = manifest["targets"]["cuda"]
    graph = target["worker_options"]["graph"]
    coverage = row_coverage(graph, examples)
    counts = iteration_coverage(graph, examples)
    width = target["max_sessions"] if coverage else 1
    plan = offer(base, library, regions, providers=providers)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/"offer.json"
        path.write_text(json.dumps(plan, allow_nan=False))
        staged = Path(tmp)/"candidate"
        subprocess.run([host, "import", "--graph", base, staged, "--plan", path,
                        "--operator-library", library, "--batch-size", str(width)], check=True, timeout=180, stdout=subprocess.DEVNULL)
        mapping = json.loads((staged/"mapping.json").read_bytes())
        package = staged/"package"
        if (mapping.get("native_plan") != plan or sha(package/"weights.bin") != plan["weights_sha256"]
                or sha(package/"graph_ops.so") != plan["library_sha256"]
                or sha(package/"worker") != sha(base/"package/worker")):
            raise ValueError("unconfirmed native deployment or mismatched worker")
        built = json.loads((package/"muxrt_model.json").read_bytes())["targets"]["cuda"]
        if (built["max_sessions"] != width or built.get("step_batch") != target.get("step_batch")
                or any(built["worker_options"]["graph"].get(k) != graph.get(k)
                       for k in ("row_range", "max_iterations"))
                or built.get("state_spec") != target.get("state_spec")
                or built["execution_plan"]["states"] != target["execution_plan"]["states"]):
            raise ValueError("native region changed bounds, states or batching")
        deployment = json.loads((base/"deploy.json").read_bytes())
        if coverage and "scheduler" in deployment:
            from .strategies import bind_scheduler
            bind_scheduler(staged, deployment["scheduler"])
        original = replay(host, base, examples)
        if replay(host, staged, examples) != original:
            raise ValueError("native graph output mismatch")
        report = dict(version=1, examples=len(examples), host_sha256=sha(host),
                      examples_sha256=graph_digest(examples), outputs_sha256=hashlib.sha256(original.encode()).hexdigest(),
                      original_manifest_sha256=sha(base/"package/muxrt_model.json"),
                      files={f.name: sha(f) for f in package.iterdir()}, plan=plan)
        if counts:
            report["checked_iterations"] = counts
        if coverage:
            report["checked_rows"] = coverage
        (staged/"native-check.json").write_text(json.dumps(report, indent=2)+"\n")
        staged.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("muxrt", "base", "output", "library", "examples"):
        parser.add_argument("--"+key, required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--regions", type=Path)
    source.add_argument("--provider", action="append", metavar="MODULE:CALLABLE")
    args = parser.parse_args()
    regions = json.loads(args.regions.read_bytes()) if args.regions else None
    providers = [load(spec) for spec in args.provider or ()]
    print(json.dumps(build(args.muxrt, args.base, args.output, args.library,
                           regions, json.loads(args.examples.read_bytes()), providers=providers), indent=2))
