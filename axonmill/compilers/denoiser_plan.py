"""Offer implementation choices for a normalized FP32 denoiser without shipping plugin code."""
import argparse
import hashlib
import json
from pathlib import Path

from .channel_view import candidates as channel_views
from .implicit_conv import candidates as implicit_conv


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
    selected = {}
    if observation is not None:
        if observation["worker_sha256"] != digest(package/"worker"):
            raise ValueError("trace does not match the worker")
        if observation["descriptor_sha256"] != hashlib.sha256(source).hexdigest():
            raise ValueError("trace does not match descriptor")
        selected.update(dict.fromkeys(implicit_conv(graph, observation, minimum_bytes), "implicit_3x3"))
    if views:
        selected.update(dict.fromkeys(channel_views(graph), "channel_view"))
    choices = [dict(node=index, implementation=selected[index]) for index in sorted(selected)]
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
