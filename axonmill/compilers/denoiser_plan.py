"""Offer implementation choices for a normalized FP32 denoiser without shipping plugin code."""
import argparse
import hashlib
import json
from pathlib import Path

from .channel_view import rewrite as channel_views
from .implicit_conv import rewrite as implicit_conv


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_plan(base, views=False, observation=None, minimum_bytes=0):
    package = base/"package"
    source = (package/"plugin.json").read_bytes()
    graph = json.loads(source)["denoiser"]
    if graph["version"] != 1 or any("implementation" in node for node in graph["nodes"]):
        raise ValueError("expected an unoptimized denoiser v1")
    if not views and observation is None:
        raise ValueError("choose channel views or supply convolution observations")
    if observation is None and minimum_bytes:
        raise ValueError("convolution threshold requires observations")
    if observation is not None:
        if observation["worker_sha256"] != digest(package/"worker"):
            raise ValueError("trace does not match the worker")
        candidate, _ = implicit_conv(source, observation, minimum_bytes)
        source = json.dumps(candidate).encode()
    if views:
        candidate, _ = channel_views(source)
    choices = []
    for index, node in enumerate(candidate["denoiser"]["nodes"], 2):
        if "implementation" in node:
            choices.append(dict(node=index, implementation=node.pop("implementation")))
    if candidate["denoiser"] != graph or not choices:
        raise ValueError("expected implementation-only changes")
    canonical = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    return dict(schema="denoiser-implementations-v1", graph_sha256=hashlib.sha256(canonical).hexdigest(),
                weights_sha256=digest(package/"diffusion_pytorch_model.safetensors"), choices=choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--channel-views", action="store_true")
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--minimum-bytes", type=int, default=0)
    args = parser.parse_args()
    observation = json.loads(args.observations.read_bytes()) if args.observations else None
    plan = compile_plan(args.base, args.channel_views, observation, args.minimum_bytes)
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
