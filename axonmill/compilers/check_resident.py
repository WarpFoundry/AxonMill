"""Link live service correctness to offline decoder trials without transferring timings."""
import argparse
import hashlib
import json
from pathlib import Path

from .resident_graphs import compare, digest, read, tokens


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_cases(binding, tasks, cases):
    count = binding.get("decode", 16) + 1
    expected = [(0, 32), (0, 64), (1, 32), (1, 64), (0, 32), (1, 64)]
    seen, turns, matched = {}, set(), set()
    for i, ((index, length), case) in enumerate(zip(expected, cases, strict=True)):
        name = "ab"[index]
        model = binding["models"][name]
        start = binding["token_start"]
        prompt = dict(token_ids=list(range(start, start+length)), max_new_tokens=count)
        request = dict(task=tasks[index], model="graph-group", input=prompt,
                       id=str(i) if i < 4 else f"mixed-{index*3}")
        ids = case["actual"]
        tokens(ids, count, model["vocab"])
        tokens(case["expected"], count, model["vocab"])
        if (case["request"] != request or case["expected"] != ids
                or seen.setdefault((index, length), ids) != ids):
            raise ValueError("service output or input differs from isolated reference")
        if length == binding["length"] and ids == model["ids"]:
            matched.add(name)
        trace = case["turns"]
        if (len(trace) != count or any(type(t) is not int or t < 0 for t in trace)
                or sorted(set(trace)) != trace or turns.intersection(trace)):
            raise ValueError("invalid service turns")
        turns.update(trace)
    a, b = [c["turns"] for c in cases[-2:]]
    if len(matched) != 2 or max(a[0], b[0]) >= min(a[-1], b[-1]):
        raise ValueError("missing replay match or cross-task interleaving")
    return len(turns)


def source_graph(graph, record, identity):
    """Reconstruct private storage and capture flags without modifying the shared graph."""
    prefix = graph["prefix"]
    if "decode_graph" in prefix or "reserved_session" in prefix:
        raise ValueError("single-session resource in a shared graph")
    flags = {}
    for flag in ("decode_graph", "reserved_session"):
        marker = "source_" + flag
        if marker in record:
            if record[marker] is not True:
                raise ValueError("invalid source replay marker")
            flags[flag] = identity[marker] = True
    if "reserved_session" in flags and ("decode_graph" not in flags or prefix.get("contiguous_history") is not True):
        raise ValueError("invalid source reservation")
    return dict(graph, prefix=dict(prefix, **flags))


def check_package(binding, group, service):
    folder = group/"package"
    path = folder/"muxrt_model.json"
    desc = read(path)
    tasks = desc["tasks"]
    target = desc["targets"]["cuda"]
    members = target["worker_options"]["resident_graphs"]
    mapping = read(group/"mapping.json")["members"]
    if (len(set(tasks)) != 2 or set(mapping) != set(tasks)
            or sha(path) != service["manifest_sha256"] or sha(folder/"worker") != service["worker_sha256"]):
        raise ValueError("group identity mismatch")
    size = 0
    slots = []
    for i, (task, item, name) in enumerate(zip(tasks, members, "ab", strict=True)):
        model = binding["models"][name]
        weights = folder/f"weights{i}.bin"
        n = weights.stat().st_size
        size += n
        slots.append(model["session_mib"])
        identity = {k: model[k] for k in ("graph_sha256", "weights_sha256",
                    "manifest_sha256", "worker_sha256", "session_mib", "direct_stream") if k in model}
        graph = source_graph(item["graph"], mapping[task], identity)
        if (item["task"] != task or sha(weights) != model["weights_sha256"]
                or mapping[task] != identity):
            raise ValueError("unexpected source decoder")
        # Compare the exact scalar identity, including any reconstructed storage policy.
        scalar = dict(native_worker="worker", session_mib={"$device": slots[-1]},
                      resident_mib={"$device": 448+(n+1048575)//1048576, "cpu:0": 256},
                      work_mib={"$device": 16}, worker_options=dict(graph=graph),
                      execution_plan=item["execution_plan"], state_spec=item["state_spec"])
        source = dict(abi=1, model="graph", tasks=["forward"], files=["weights.bin", "worker"],
                      targets=dict(cuda=scalar))
        data = json.dumps(source, sort_keys=True, allow_nan=False).encode()
        if hashlib.sha256(data).hexdigest() != model["graph_sha256"]:
            raise ValueError("changed graph or execution state")
    resident = 448+(size+1048575)//1048576
    expected = dict(native_worker="worker", max_sessions=2, resident_mib={"$device": resident, "cpu:0": 512},
                    session_mib={"$device": max(slots)}, work_mib={"$device": 16},
                    worker_options=dict(resident_graphs=members))
    if desc != dict(abi=1, model="graph-group", files=["weights0.bin", "weights1.bin", "worker"],
                    tasks=tasks, targets=dict(cuda=expected)):
        raise ValueError("unexpected deployment envelope")
    return dict(host_sha256=digest(service["host_sha256"]), worker_sha256=service["worker_sha256"],
                manifest_sha256=service["manifest_sha256"], reserved_mib=resident+2*max(slots)+16,
                replay_length=binding["length"], tasks=tasks)


def validate_slots(rows, cases):
    for row, drop, queued, survivor in zip(rows, (0, 3), (1, 2), (3, 0), strict=True):
        def key(i):
            return f"slot-{drop}-{i}"

        expected = {key(i): cases[i]["expected"] for i in (queued, survivor)}
        if (row["before"] != [key(0), key(3)] or row["cancelled"] != key(drop)
                or row["queued"] != key(queued) or row["after"] != sorted(expected)
                or row["late_error"] != "unknown session " + key(drop)
                or row["outputs"] != expected or row["remaining"] != []):
            raise ValueError("invalid cancellation or continuation")
    return len(rows)


def check(binding, group, service, *, require_slots=False):
    package = check_package(binding, group, service)
    report = dict(package, matched_tokens=validate_cases(binding, package["tasks"], service["cases"]))
    if require_slots or "slots" in service:
        report["slot_reuses"] = validate_slots(service.get("slots", []), service["cases"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plain", "reduced", "group", "service"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--require-slots", action="store_true")
    args = parser.parse_args()
    report = compare(read(args.plain), read(args.reduced))
    print(json.dumps(check(report["binding"], args.group, read(args.service), require_slots=args.require_slots), indent=2))
