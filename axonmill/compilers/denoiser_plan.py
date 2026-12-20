"""Offer implementation choices for a normalized FP32 denoiser without shipping plugin code."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from .phase_memory import scratch_slots
from .channel_view import spatial_views
from .implicit_conv import candidates as implicit_conv


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_plan(base, views=False, observation=None, minimum_bytes=0, scratch=False, *, nearest=False):
    plan, _ = _compile(base/"package", views, observation, minimum_bytes, scratch, nearest=nearest)
    return plan


def _compile(package, views=False, observation=None, minimum_bytes=0, scratch=False, *, nearest=False):
    source = (package/"plugin.json").read_bytes()
    descriptor = json.loads(source)
    graph = descriptor["denoiser"]
    if graph["version"] != 1 or "scratch_slots" in graph or (
            not scratch and any("implementation" in node for node in graph["nodes"])):
        raise ValueError("expected an unoptimized denoiser v1")
    if scratch and (views or nearest or minimum_bytes or observation is None):
        raise ValueError("scratch planning requires a matching unmodified phase trace")
    if not views and not nearest and observation is None:
        raise ValueError("choose views or supply convolution observations")
    if observation is None and minimum_bytes:
        raise ValueError("convolution threshold requires observations")
    weights = digest(package/"diffusion_pytorch_model.safetensors")
    selected = {}
    if observation is not None:
        if observation["worker_sha256"] != digest(package/"worker"):
            raise ValueError("trace does not match the worker")
        if observation["descriptor_sha256"] != hashlib.sha256(source).hexdigest():
            raise ValueError("trace does not match descriptor")
        if observation.get("weights_sha256") != weights:
            raise ValueError("trace does not match weights; recapture observations from this deployment")
        if scratch:
            if not 0 < len(observation["nodes"]) <= 3 + 2 * len(graph["nodes"]):
                raise ValueError("invalid lowered node count")
            # Bind to the original normalized graph. Retain the exact choices
            # that produced this trace, since rewrites can remove physical nodes.
            for index, node in enumerate(graph["nodes"], 2):
                if "implementation" in node:
                    selected[index] = node.pop("implementation")
        else:
            selected.update(dict.fromkeys(implicit_conv(graph, observation, minimum_bytes), "implicit_3x3"))
    if views or nearest:
        selected.update(spatial_views(graph, channels=views, nearest=nearest))
    choices = [dict(node=index, implementation=selected[index]) for index in sorted(selected)]
    selection = (dict(schema="denoiser-scratch-v1", choices=choices, scratch_slots=scratch_slots(observation))
                 if scratch else dict(schema="denoiser-implementations-v1", choices=choices))
    plan = dict(**selection, graph_sha256=hashlib.sha256(canonical(graph)).hexdigest(),
                weights_sha256=weights)
    return plan, descriptor


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def build_deployment(muxrt, base, checkpoint, graph, output, **options):
    """Import with the installed CLI and compare its result before publication."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    package = base/"package"
    plan, expected = _compile(package, **options)
    observation = options.get("observation")
    artifacts = {name: digest(package/name) for name in ("config.json", "scheduler_config.json")}
    artifacts["worker"] = observation["worker_sha256"] if observation is not None else digest(package/"worker")
    artifacts["diffusion_pytorch_model.safetensors"] = plan["weights_sha256"]
    logical = expected["denoiser"]
    for choice in plan["choices"]:
        logical["nodes"][choice["node"]-2]["implementation"] = choice["implementation"]
    if "scratch_slots" in plan:
        logical["scratch_slots"] = plan["scratch_slots"]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        proposal, final = Path(tmp)/"plan.json", Path(tmp)/"candidate"
        proposal.write_bytes(canonical(plan) + b"\n")
        subprocess.run([muxrt.resolve(strict=True), "import", checkpoint, final,
                        "--graph", graph, "--plan", proposal], check=True, stdout=subprocess.DEVNULL)
        installed = final/"package"
        descriptor = json.loads((installed/"plugin.json").read_bytes())
        if canonical(descriptor) != canonical(expected):
            raise ValueError("importer changed denoiser choices, scratch slots or plugin contract")
        for name, identity in artifacts.items():
            if digest(installed/name) != identity:
                raise ValueError(f"importer changed {name}")
        deploy = json.loads((final/"deploy.json").read_bytes())
        manifest = json.loads((installed/"muxrt_model.json").read_bytes())
        target = manifest["targets"]["cuda"]
        if (canonical(deploy) != canonical(dict(models=[dict(path="package", device="gpu", prewarm=False)]))
                or target["native_worker"] != "worker" or manifest["tasks"] != expected["tasks"]
                or sorted(manifest["files"]) != sorted([*artifacts, "plugin.json"])):
            raise ValueError("unexpected denoiser deployment")
        task = target["execution_plan"]["tasks"]["diffuse"]
        nodes = task["phases"]["denoise"]["nodes"]
        if task["entry"] != "denoise" or not nodes or nodes[-1].get("write") != "latent":
            raise ValueError("missing denoising phase or latent update")
        if "scratch_slots" in plan and canonical(nodes) != canonical(observation["nodes"]):
            raise ValueError("scratch import changed measured phase topology")
        if proposal.read_bytes() != canonical(plan) + b"\n":
            raise ValueError("importer changed denoiser plan")
        proposal.rename(final/"denoiser-plan.json")
        final.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--muxrt", type=Path, help="publish a checked deployment directory instead of plan JSON")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--channel-views", action="store_true")
    parser.add_argument("--nearest-views", action="store_true")
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--minimum-bytes", type=int, default=0)
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    observation = json.loads(args.observations.read_bytes()) if args.observations else None
    options = dict(views=args.channel_views, observation=observation, minimum_bytes=args.minimum_bytes,
                   scratch=args.scratch, nearest=args.nearest_views)
    if args.muxrt or args.checkpoint or args.graph:
        if not (args.muxrt and args.checkpoint and args.graph):
            parser.error("use --muxrt, --checkpoint and --graph together")
        return build_deployment(args.muxrt, args.base, args.checkpoint, args.graph, args.output, **options)
    plan = compile_plan(args.base, **options)
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
