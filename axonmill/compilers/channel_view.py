"""Replace CHW joins with a two-input view when all uses can read it."""
import argparse
import json
from pathlib import Path


def rewrite(source):
    descriptor = json.loads(source)
    graph = descriptor["denoiser"]
    nodes = graph["nodes"]
    if graph["version"] != 1 or not isinstance(nodes, list) or not nodes:
        raise ValueError("expected a denoiser v1 graph")
    readers = [[] for _ in range(len(nodes)+2)]
    for index, node in enumerate(nodes, 2):
        for slot, arg in enumerate(node["inputs"]):
            if type(arg) is not int or not 0 <= arg < index:
                raise ValueError("invalid graph dependency")
            readers[arg].append((node, slot))

    def supported(node, slot):
        return slot == 0 and (node["op"] == "norm" or (
            node["op"] == "project" and type(node.get("kernel")) is int
            and node["kernel"] == 1 and "implementation" not in node))

    selected = []
    for index, node in enumerate(nodes, 2):
        if node["op"] != "concat" or "implementation" in node:
            continue
        args = node["inputs"]
        if (len(args) == 2 and args[0] != args[1] and readers[index]
                and all(supported(*use) for use in readers[index])):
            node["implementation"] = "channel_view"
            selected.append(index)
    if not selected:
        raise ValueError("no eligible channel join")
    return descriptor, selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    descriptor, indices = rewrite(args.source.read_bytes())
    args.output.write_text(json.dumps(descriptor, sort_keys=True, separators=(",", ":"))+"\n")
    print(json.dumps(dict(channel_views=indices)))
