"""Replace single-use unfolded inputs with a native implicit 3x3 implementation."""
import argparse
import hashlib
import json
from pathlib import Path

from .phase_memory import analyze


def rewrite(source, observation, minimum_bytes):
    if type(minimum_bytes) is not int or minimum_bytes < 0:
        raise ValueError("invalid materialization threshold")
    if hashlib.sha256(source).hexdigest() != observation["descriptor_sha256"]:
        raise ValueError("trace does not match descriptor")
    descriptor = json.loads(source)
    graph = descriptor["denoiser"]
    if graph["version"] != 1:
        raise ValueError("unsupported graph version")
    report = analyze(observation)
    pairs = {n["op"]: (n, s) for n, s in zip(observation["nodes"], observation["outputs"], strict=True)}
    if len(pairs) != report["nodes"]:
        raise ValueError("expected unique physical operator names")
    selected = {}
    for edge in report["single_use_edges"]:
        if not (edge["producer"].startswith("unfold.") and edge["consumer"].startswith("gemm.")):
            continue
        unfold, tile = pairs[edge["producer"]]
        gemm, result = pairs[edge["consumer"]]
        origin = tile["logical"]
        if (type(origin) is not int or not 2 <= origin < 2+len(graph["nodes"])
                or result["logical"] != origin or gemm["inputs"][0] != unfold["id"]):
            raise ValueError("invalid convolution origin")
        node = graph["nodes"][origin-2]
        depth, h, w = tile["shape"]
        if (node["op"] != "project" or node["kernel"] != 3 or "implementation" in node
                or w <= 0 or h != w or w & (w-1) or depth % 9 or tile["bytes"] != depth*h*w*4
                or result["shape"] != [node["channels"], h, w]):
            raise ValueError("incompatible convolution trace")
        if tile["bytes"] >= minimum_bytes:
            node["implementation"] = "implicit_3x3"
            selected[origin] = tile["bytes"]
    if not selected:
        raise ValueError("no eligible convolution")
    return descriptor, dict(projections=len(selected), removed_payload_bytes=sum(selected.values()),
                            minimum_bytes=minimum_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("descriptor", "trace", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--minimum-bytes", type=int, required=True)
    args = parser.parse_args()
    descriptor, report = rewrite(args.descriptor.read_bytes(), json.loads(args.trace.read_bytes()),
                                 args.minimum_bytes)
    args.output.write_text(json.dumps(descriptor, sort_keys=True, separators=(",", ":"))+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
