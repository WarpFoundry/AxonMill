"""Estimate transient pressure and single-use materializations from a phase trace."""
import argparse
from collections import Counter
import json
from pathlib import Path


def analyze(report, alignment=256):
    if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")
    nodes, outputs = report["nodes"], report["outputs"]
    if not nodes or len(nodes) != len(outputs):
        raise ValueError("incomplete phase observations")
    sizes, ops, consumers = {}, {}, {}
    for node, sample in zip(nodes, outputs, strict=True):
        name = node["id"]
        if name in sizes or sample["id"] != name:
            raise ValueError("duplicate or out-of-order observation")
        for arg in node["inputs"]:
            if arg not in consumers:
                raise ValueError("unknown or forward input")
            consumers[arg].append(name)
        consumers[name] = []
        size = sample["bytes"]
        if type(size) is not int or size <= 0:
            raise ValueError("invalid output size")
        sizes[name] = size
        ops[name] = node["op"]

    # Exclude cache entries, state and the phase result. Count repeated
    # operands separately, reserving the output before releasing its inputs.
    transient = {n["id"] for n in nodes[:-1] if not n.get("write") and not n.get("reuse")}
    uses = Counter({k: len(v) for k, v in consumers.items()})
    charges = {k: (sizes[k] + alignment - 1) // alignment * alignment for k in transient}
    live = peak = charged = peak_charged = 0
    charged_at = None
    peak_node = None
    edges = []
    for node in nodes:
        name = node["id"]
        if name in transient:
            charged += charges[name]
            if charged > peak_charged:
                peak_charged, charged_at = charged, name
            live += sizes[name]
            if live > peak:
                peak, peak_node = live, name
            if len(consumers[name]) == 1 and not node.get("reads") and node["inputs"]:
                reader, = consumers[name]
                edges.append(dict(producer=ops[name], consumer=ops[reader], bytes=sizes[name]))
        for arg in node["inputs"]:
            uses[arg] -= 1
            if not uses[arg] and arg in transient:
                live -= sizes[arg]
                charged -= charges[arg]
        if not uses[name] and name in transient:
            live -= sizes[name]
            charged -= charges[name]
    if live or charged:
        raise ValueError("unreleased transient output")
    return dict(nodes=len(nodes), transient_outputs=len(transient), peak_payload_bytes=peak,
                alignment_bytes=alignment, peak_aligned_bytes=peak_charged,
                peak_aligned_at=charged_at, peak_at=peak_node,
                cumulative_payload_bytes=sum(sizes[n] for n in transient),
                single_use_edges=sorted(edges, key=lambda edge: -edge["bytes"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--alignment", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.report.read_text()), args.alignment), indent=2))


if __name__ == "__main__":
    main()
