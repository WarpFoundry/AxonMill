"""Place temporary BF16 outputs using a matching MuxRT prefix inspection."""
import argparse
import hashlib
import json
from pathlib import Path

from .phase_memory import pack_bounds
from .prefix import verify_target, verify_weights


def layout(nodes, bounds, plan, row_bytes=None):
    sizes = dict(bounds)
    if row_bytes is not None:
        name = plan["last_logits"]
        limit = plan.get("diagnostic_rows", plan["prefill_rows"])
        if sizes.get(name) != (row_bytes * limit + 255) // 256 * 256:
            raise ValueError("diagnostic projection bound mismatch")
        sizes[name] = row_bytes
    total, slots = pack_bounds(nodes, sizes)
    result = dict(plan, scratch_slots=slots)
    if row_bytes is not None:
        # Grow the diagnostic tile up to the existing slot capacity without
        # changing production prefill or the number of logits returned.
        outputs = [n["id"] for n in nodes if n["id"] in sizes]
        assigned = dict(zip(outputs, slots, strict=True))
        shared = max(sizes[k] for k in outputs if assigned[k] == assigned[name])
        result["diagnostic_rows"] = min(limit, ((shared + 255) // 256 * 256) // row_bytes)
    return total, result


def compile_slots(folder, plan, compact=False):
    target = json.loads((folder/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]
    mapping = json.loads((folder/"mapping.json").read_bytes())
    verify_weights(folder, plan)
    return _compile(target, mapping, plan, target["max_sessions"], compact)


def compile_inspection(report, plan, batch_size, compact=False):
    if type(report.get("version")) is not int or report["version"] != 1:
        raise ValueError("expected graph inspection v1")
    target = report["manifest"]["targets"]["cuda"]
    return _compile(target, report["mapping"], plan, batch_size, compact)


def _compile(target, mapping, plan, batch_size, compact):
    graph = target["worker_options"]["graph"]
    if "scratch_slots" in plan or plan.get("generation") != "greedy" or plan["fallback"] is not None:
        raise ValueError("expected an unpacked incremental generation plan")
    digest = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()
    if mapping["graph_sha256"] != digest or mapping["weights_sha256"] != plan["weights_sha256"]:
        raise ValueError("inspection does not match prefix deployment")
    verify_target(target, plan, batch_size)
    phases = target["execution_plan"]["tasks"]["forward"]["phases"]
    nodes = phases["prefill"]["nodes"]
    if phases["decode"]["nodes"] != nodes or "scratch_bounds" not in mapping:
        raise ValueError("expected shared prefill and decode inspection bounds")
    bounds = mapping["scratch_bounds"]
    if set(bounds) != {n["id"] for n in nodes if "write" not in n}:
        raise ValueError("incomplete scratch bounds")
    if compact and "last_logits" not in plan:
        raise ValueError("compact diagnostics require a terminal projection")
    width = graph["nodes"][-1]["shape"][1] if compact else None
    total, result = layout(nodes, bounds, plan, 2 * width if compact else None)
    if total > sum(mapping["scratch_slots"]):
        raise ValueError("candidate increases the inspected scratch reservation")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compact-diagnostics", action="store_true")
    args = parser.parse_args()
    result = compile_slots(args.deployment, json.loads(args.plan.read_bytes()), args.compact_diagnostics)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
