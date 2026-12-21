"""Estimate transient pressure and single-use materializations from a phase trace."""
import argparse
from bisect import bisect_left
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
    if any("borrowed_state" in sample for sample in outputs):
        raise ValueError("expected materialized initial outputs")
    result = _pressure(nodes, sizes, ops, consumers, transient, alignment)
    if "continuation_outputs" in report:
        borrowed = _state_inputs(nodes, outputs, report["continuation_outputs"], transient)
        later = _pressure(nodes, sizes, ops, consumers, transient - borrowed, alignment)
        # Edge candidates are unchanged because borrowed values are sources.
        del later["single_use_edges"]
        result["continuation"] = dict(**later, borrowed_inputs=sorted(borrowed),
                                      borrowed_input_bytes=sum(sizes[k] for k in borrowed))
    return result


def _state_inputs(nodes, outputs, continuation, transient):
    """Only trust observed aliases of a compatible state produced by this phase."""
    writers = {}
    for node, sample in zip(nodes, outputs, strict=True):
        if node.get("write"):
            writers.setdefault(node["write"], []).append(sample)
    borrowed = set()
    for node, initial, later in zip(nodes, outputs, continuation, strict=True):
        if {k: v for k, v in later.items() if k != "borrowed_state"} != initial:
            raise ValueError("continuation changed phase observations")
        if "borrowed_state" not in later:
            continue
        state = later["borrowed_state"]
        if (not isinstance(state, str) or not state or node.get("reads") != [state]
                or node["inputs"] or node["id"] not in transient or len(writers.get(state, [])) != 1):
            raise ValueError("invalid borrowed state input")
        writer, = writers[state]
        if (not initial.get("shape") or writer.get("shape") != initial["shape"]
                or writer["bytes"] != initial["bytes"]):
            raise ValueError("incompatible state writer")
        borrowed.add(node["id"])
    return borrowed


def _pressure(nodes, sizes, ops, consumers, transient, alignment):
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


def scratch_slots(report):
    """Pack large tensors first, retaining inclusive producer/consumer intervals."""
    analyze(report)
    nodes = report["nodes"]
    sizes = {node["id"]: output["bytes"]
             for node, output in zip(nodes[:-1], report["outputs"][:-1], strict=True)
             if not node.get("write") and not node.get("reuse")}
    return pack_bounds(nodes, sizes)[1]


def pack_bounds(nodes, sizes):
    """Pack only registered temporaries. Other outputs still consume their inputs."""
    last = {}
    for i, node in enumerate(nodes):
        for arg in node["inputs"]:
            if arg not in last:
                raise ValueError("unknown scratch input")
            last[arg] = i
        name = node["id"]
        if name in last or (name in sizes and ("write" in node or node.get("reuse"))):
            raise ValueError("duplicate or persistent scratch output")
        last[name] = i
    if sizes.keys() - last.keys() or any(type(n) is not int or n <= 0 for n in sizes.values()):
        raise ValueError("invalid scratch bounds")
    spans = [(i, last[node["id"]], (sizes[node["id"]] + 255) // 256)
             for i, node in enumerate(nodes) if node["id"] in sizes]

    # One bit per node includes the final reader. Bound the cost of storing
    # one mask per temporary. Very large traces retain the interval search.
    masks = {start: ((1 << (end-start+1))-1) << start for start, end, _ in spans} if len(nodes) <= 4096 else None

    def pack(order):
        bins = []
        capacities = []
        assignments = {}
        for start, end, size in order:
            if masks is not None:
                mask = masks[start]
                for slot, used in enumerate(bins):
                    if not used & mask:
                        break
                else:
                    slot = len(bins)
                    bins.append(0)
                    capacities.append(0)
                bins[slot] |= mask
            else:
                slot = insert_interval(bins, start, end)
                if slot == len(capacities):
                    capacities.append(0)
            capacities[slot] = max(capacities[slot], size)
            assignments[start] = slot
        dense = {}
        return sum(capacities) * 256, [dense.setdefault(assignments[i], len(dense)) for i, _, _ in spans]

    def insert_interval(bins, start, end):
        for slot, intervals in enumerate(bins):
            # Only adjacent intervals can intersect this inclusive lifetime.
            at = bisect_left(intervals, (start,))
            if at and intervals[at-1][1] >= start:
                continue
            if at == len(intervals) or end < intervals[at][0]:
                intervals.insert(at, (start, end))
                return slot
        bins.append([(start, end)])
        return len(bins)-1

    return min(pack(sorted(spans, key=key)) for key in (
        lambda x: (-x[2], x[0]), lambda x: (-x[2], -x[0]),
        lambda x: (-x[2], x[0]-x[1]), lambda x: (x[0],)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--alignment", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.report.read_text()), args.alignment), indent=2))


if __name__ == "__main__":
    main()
