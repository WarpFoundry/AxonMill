"""Offer implementation choices for a normalized FP32 denoiser without shipping plugin code."""
import argparse
import hashlib
import json
from pathlib import Path

from .phase_memory import scratch_slots
from .channel_view import candidates as channel_views, nearest_views
from .implicit_conv import candidates as implicit_conv


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_plan(base, views=False, observation=None, minimum_bytes=0, scratch=False, *, nearest=False):
    package = base/"package"
    source = (package/"plugin.json").read_bytes()
    graph = json.loads(source)["denoiser"]
    if graph["version"] != 1 or "scratch_slots" in graph or (
            not scratch and any("implementation" in node for node in graph["nodes"])):
        raise ValueError("expected an unoptimized denoiser v1")
    if scratch and (views or nearest or minimum_bytes or observation is None):
        raise ValueError("scratch planning requires a matching unmodified phase trace")
    if not views and not nearest and observation is None:
        raise ValueError("choose views or supply convolution observations")
    if observation is None and minimum_bytes:
        raise ValueError("convolution threshold requires observations")
    selected = {}
    if observation is not None:
        if observation["worker_sha256"] != digest(package/"worker"):
            raise ValueError("trace does not match the worker")
        if observation["descriptor_sha256"] != hashlib.sha256(source).hexdigest():
            raise ValueError("trace does not match descriptor")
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
    if views:
        selected.update(dict.fromkeys(channel_views(graph), "channel_view"))
    if nearest:
        selected.update(dict.fromkeys(nearest_views(graph), "nearest_view"))
    choices = [dict(node=index, implementation=selected[index]) for index in sorted(selected)]
    canonical = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    selection = (dict(schema="denoiser-scratch-v1", choices=choices, scratch_slots=scratch_slots(observation))
                 if scratch else dict(schema="denoiser-implementations-v1", choices=choices))
    return dict(**selection, graph_sha256=hashlib.sha256(canonical).hexdigest(),
                weights_sha256=digest(package/"diffusion_pytorch_model.safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--channel-views", action="store_true")
    parser.add_argument("--nearest-views", action="store_true")
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--minimum-bytes", type=int, default=0)
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    observation = json.loads(args.observations.read_bytes()) if args.observations else None
    plan = compile_plan(args.base, args.channel_views, observation, args.minimum_bytes, args.scratch, nearest=args.nearest_views)
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
