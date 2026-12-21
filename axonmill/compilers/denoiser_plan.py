"""Offer implementation choices for a normalized FP32 denoiser without shipping plugin code."""
import argparse
from copy import deepcopy
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from . import strategies
from .phase_memory import scratch_slots
from .channel_view import spatial_views
from .implicit_conv import candidates as implicit_conv


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_plan(base, views=False, observation=None, minimum_bytes=0, scratch=False, *, nearest=False):
    plan, _ = _compile(base/"package", views, observation, minimum_bytes, scratch, nearest=nearest)
    return plan


def _compile(package, views=False, observation=None, minimum_bytes=0, scratch=False, *, nearest=False, seed=False):
    source = (package/"plugin.json").read_bytes()
    descriptor = json.loads(source)
    graph = descriptor["denoiser"]
    if graph["version"] != 1 or "scratch_slots" in graph or (
            not scratch and any("implementation" in node for node in graph["nodes"])):
        raise ValueError("expected an unoptimized denoiser v1")
    if scratch and (views or nearest or minimum_bytes or observation is None):
        raise ValueError("scratch planning requires a matching unmodified phase trace")
    if not seed and not views and not nearest and observation is None:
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


def _import(muxrt, checkpoint, graph, output, plan, descriptor, artifacts, observation):
    expected = deepcopy(descriptor)
    if "scratch_slots" in plan and observation is None:
        raise ValueError("scratch proposals require a matching observation")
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
        return manifest


def _reservation(manifest, descriptor):
    target = manifest["targets"]["cuda"]
    sessions = target["max_sessions"]
    width = descriptor.get("batch_size", 1)
    per_slot = target["session_mib"]["$device"]
    if (any(type(v) is not int for v in (sessions, width, per_slot))
            or not 1 <= width <= min(sessions, 8) or sessions > 64 or per_slot < 1
            or sessions != descriptor.get("max_sessions", max(2, width))):
        raise ValueError("invalid denoiser session reservation")
    return sessions * per_slot


def build_deployment(muxrt, base, checkpoint, graph, output, *, providers=(), searches=(), selector=None,
                     max_session_mib=None, **options):
    """Publish only a checked deployment. Retain at most one staged import."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    providers = tuple(providers)
    searches = tuple(searches)
    planning = bool(providers or searches)
    if selector is not None and not planning:
        raise ValueError("selection requires at least one proposal strategy")
    if max_session_mib is not None and (type(max_session_mib) is not int or max_session_mib < 1):
        raise ValueError("expected a positive total session budget")
    package = base/"package"
    plan, descriptor = _compile(package, seed=planning, **options)
    observation = options.get("observation")
    artifacts = {name: digest(package/name) for name in ("config.json", "scheduler_config.json", "worker")}
    artifacts["diffusion_pytorch_model.safetensors"] = plan["weights_sha256"]

    def stage(path, candidate):
        return _import(muxrt, checkpoint, graph, path, candidate, descriptor, artifacts, observation)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if planning:
            request = strategies.Request(base, plan, descriptor.get("batch_size", 1), max_session_mib)
            plans, identities = {}, {}

            def measure(name, candidate):
                with tempfile.TemporaryDirectory(dir=tmp) as trial:
                    manifest = stage(Path(trial)/"trial", candidate)
                    identities[name] = hashlib.sha256(canonical(manifest)).hexdigest()
                    plans[name] = candidate
                    return strategies.Candidate(name, _reservation(manifest, descriptor))

            winner, rows = strategies.evaluate(request, providers, searches, measure, selector)
            plan = plans[winner]
        final = Path(tmp)/"selected"
        manifest = stage(final, plan)
        if max_session_mib is not None and _reservation(manifest, descriptor) > max_session_mib:
            raise ValueError("session reservation exceeds budget")
        if planning:
            if hashlib.sha256(canonical(manifest)).hexdigest() != identities[winner]:
                raise ValueError("manifest changed after inspection")
            receipt = dict(version=1, selected=winner, manifest_sha256=identities,
                           total_session_mib={c.name: c.session_mib for c in rows},
                           graph_sha256=plan["graph_sha256"], weights_sha256=plan["weights_sha256"])
            if searches:
                receipt["trial_sha256"] = {k: hashlib.sha256(canonical(v) + b"\n").hexdigest()
                                            for k, v in plans.items()}
            (final/"plan-choice.json").write_bytes(canonical(receipt) + b"\n")
        final.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--muxrt", type=Path, help="publish a checked deployment directory instead of plan JSON")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--max-session-mib", type=int, help="total device session budget across all slots")
    strategies.arguments(parser)
    parser.add_argument("--channel-views", action="store_true")
    parser.add_argument("--nearest-views", action="store_true")
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--minimum-bytes", type=int, default=0)
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    observation = json.loads(args.observations.read_bytes()) if args.observations else None
    options = dict(views=args.channel_views, observation=observation, minimum_bytes=args.minimum_bytes,
                   scratch=args.scratch, nearest=args.nearest_views)
    if args.muxrt or args.checkpoint or args.graph or args.proposer or args.pipeline or args.search or args.selector or args.max_session_mib is not None:
        if not (args.muxrt and args.checkpoint and args.graph):
            parser.error("use --muxrt, --checkpoint and --graph together")
        return build_deployment(args.muxrt, args.base, args.checkpoint, args.graph, args.output,
                                max_session_mib=args.max_session_mib, **strategies.callbacks(args), **options)
    plan = compile_plan(args.base, **options)
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
