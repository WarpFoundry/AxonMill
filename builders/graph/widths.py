"""Replay matched BF16 graph packages on warm hosts with mixed prompt lengths."""
import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import tempfile

from .batch import current_scheduler, digest, inspect, sha
from .wire import channel, outputs, read_line
from .device import CudaDevice


def jobs(lengths, count, trace=False, *, logits=False, vocab=None):
    def tokens(i, n):
        sequence = range(20+i, 20+i+n)
        return list(sequence) if vocab is None else [x % vocab for x in sequence]

    return b"".join((json.dumps(dict(model="graph", task="forward", trace=trace, id=str(i),
        input=dict(token_ids=tokens(i, n), max_new_tokens=count,
                   trace_logits=logits)))+"\n").encode() for i, n in enumerate(lengths))


def matched_packages(folders, inspector, task, compare_workers):
    """Separate same-width implementation comparisons from width selection."""
    widths, metadata = zip(*(inspector(f) for f in folders))
    extra = dict(task=task)
    if compare_workers:
        hashes = [m.pop("worker_sha256") for m in metadata]
        if len(widths) != 2 or widths[0] != widths[1] or hashes[0] == hashes[1]:
            raise ValueError("expected two different workers at the same width")
        extra.update(task=task+"-worker-comparison", workers_sha256=hashes)
    elif len(widths) < 2 or widths[0] != 1 or len(set(widths)) != len(widths):
        raise ValueError("expected distinct widths starting at one")
    if any(m != metadata[0] for m in metadata):
        raise ValueError("deployment identity mismatch")
    return widths, dict(**metadata[0], **extra)


def coverage(kinds, peaks):
    # A kind reaches a width only if every physical node attained it.
    result = {}
    for key, kind in kinds.items():
        result[kind] = min(result.get(kind, peaks[key]), peaks[key])
    return result


def node_widths(cmd, rows):
    manifest = json.loads((Path(cmd[-1]).parent/"package/muxrt_model.json").read_bytes())
    phases = manifest["targets"]["cuda"]["execution_plan"]["tasks"]["forward"]["phases"]
    kinds = {(phase, node["id"]): phase+"."+node["op"].split(".")[0]
             for phase in ("prefill", "decode") for node in phases[phase]["nodes"]}
    peaks = dict.fromkeys(kinds, 0)
    for row in rows:
        for step in row["trace"]:
            for op in step["resources"]["operators"]:
                if "node" in op:
                    node = step["phase"], "n"+str(op["node"])
                    peaks[node] = max(peaks[node], op.get("projection_requests", 0), op.get("token_requests", 0))
    return coverage(kinds, peaks)


def binding_widths(cmd, env, trial, *, vocab=None):
    lengths, count = trial["prompt_lengths"], trial["generated"]
    data = subprocess.check_output(cmd, input=jobs(lengths, count, True, vocab=vocab), timeout=60,
                                   env=dict(env, MUXRT_MEASURE_WORKER_STEPS="bindings"))
    rows = list(map(json.loads, data.splitlines()))
    if outputs(rows, len(lengths), count) != trial["output_sha256"]:
        raise ValueError("binding replay differs from timed output")
    for row in rows:
        phases = [step["phase"] for step in row["trace"]]
        prompts = len(phases) - count + 1
        if prompts < 1 or phases != ["prefill"]*prompts + ["decode"]*(count-1):
            raise ValueError("incomplete binding replay")
    return node_widths(cmd, rows)


def weakest_burst(trials):
    return [{k: min(ops[k] for ops in group) for k in group[0]}
            for group in zip(*(t["binding_widths"] for t in trials), strict=True)]


def diagnostic(cmd, env, *, vocab=None):
    lengths = [3, 4, 1, 7, 8, 8, 6, 5]
    wire = jobs(lengths, 3, True, logits=True, vocab=vocab)
    data = subprocess.check_output(cmd, input=wire, timeout=60,
                                   env=dict(env, MUXRT_MEASURE_WORKER_STEPS="1"))
    rows = list(map(json.loads, data.splitlines()))
    logits, shared = {}, {"prefill": 0, "decode": 0}
    for row in rows:
        scores = []
        for step in row["trace"]:
            for op in step["resources"]["operators"]:
                if "logits" in op:
                    if op["position"] != len(scores) or not op["logits"]:
                        raise ValueError("invalid logit trace")
                    scores.append(digest(op["logits"]))
                if op.get("projection_requests", 1) > 1:
                    key = step["phase"]
                    shared[key] = max(shared[key], op["projection_requests"])
        if len(scores) != lengths[int(row["id"])]+2:
            raise ValueError("incomplete logit trace")
        logits[row["id"]] = scores
    requests = list(map(json.loads, jobs(lengths, 3, vocab=vocab).splitlines()))
    requests[2]["input"]["token_ids"] = [vocab if vocab is not None else 9999999]
    bad = "".join(json.dumps(r)+"\n" for r in requests).encode()
    replies = subprocess.check_output(cmd, input=bad, timeout=60, env=env)
    peers = {r["id"]: r for r in map(json.loads, replies.splitlines())}
    if (len(peers) != len(lengths) or peers["2"].get("error") != "token out of vocabulary"
            or any(peers[r["id"]].get("ok") != r["ok"] for r in rows if r["id"] != "2")):
        raise ValueError("failed request affected peers")
    return digest([outputs(rows, len(lengths), 3), logits]), shared, node_widths(cmd, rows)


@contextmanager
def warm(cmd, env, validate=outputs, *, on_start=None):
    with channel(cmd, env=env, start_new_session=on_start is not None, shutdown=15) as proc:
        if on_start:
            on_start(proc.pid)

        def exchange(wire, size, count):
            start = time.perf_counter_ns()
            proc.stdin.write(wire)
            proc.stdin.flush()
            lines = [read_line(proc)[0] for _ in range(size)]
            elapsed = (time.perf_counter_ns()-start)/1e6
            return validate(list(map(json.loads, lines)), size, count), elapsed
        yield exchange


def paired(commands, env, validate, workloads):
    trials = []
    with ExitStack() as stack:
        hosts = [stack.enter_context(warm(cmd, env, validate)) for cmd in commands]
        for wire, size, count, workload in workloads:
            samples = [[] for _ in hosts]
            orders, hashes = [], set()
            for i in range(-2, 10):
                order = [(i+j) % len(hosts) for j in range(len(hosts))]
                for j in order:
                    result, ms = hosts[j](wire, size, count)
                    hashes.add(result)
                    if len(hashes) != 1:
                        raise ValueError("request output mismatch")
                    if i >= 0:
                        samples[j].append(round(ms, 4))
                if i >= 0:
                    orders.append(order)
            trials.append(dict(**workload, output_sha256=hashes.pop(),
                               orders=orders, burst_ms=samples))
    return trials


def width_workloads(panel, capacity):
    """Validate the requested bursts against the deployed decoder's row bound."""
    if (not isinstance(panel, dict) or set(panel) != {"schema", "bursts"}
            or panel["schema"] != "decoder-width-workloads-v1"
            or not isinstance(panel["bursts"], list)):
        raise ValueError("expected decoder-width-workloads-v1")
    seen = set()
    for burst in panel["bursts"]:
        if not isinstance(burst, dict) or set(burst) != {"prompt_lengths", "generated"}:
            raise ValueError("invalid decoder burst")
        lengths, count = burst["prompt_lengths"], burst["generated"]
        if (not isinstance(lengths, list) or not lengths
                or any(type(n) is not int or n < 1 for n in [*lengths, count])
                or max(lengths)+count-1 > capacity):
            raise ValueError("invalid burst lengths or decoder capacity exceeded")
        seen.add((tuple(lengths), count))
    if len(seen) < 2:
        raise ValueError("expected at least two distinct decoder bursts")
    return panel["bursts"]


def main(argv=None, *, host=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     prog="axonmill-graph --muxrt HOST --measure-widths" if host else None)
    if host is None:
        parser.add_argument("host", type=Path)
    else:
        parser.set_defaults(host=host)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--fixed-sessions", type=int, help="require a common decoder admission limit")
    parser.add_argument("--width-workloads", type=Path, help="decoder-width-workloads-v1 JSON")
    parser.add_argument("--compare-workers", action="store_true")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="muxrt-widths-") as cache:
        measure(args, cache)


def measure(args, cache):
    scheduler = current_scheduler() if args.fixed_sessions is not None else "round-robin"
    env = dict(os.environ, MUXRT_POLICY=scheduler, MUXRT_CACHE=cache)
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS",
                "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "CUDA_INJECTION64_PATH"):
        env.pop(key, None)
    inspector = partial(inspect, fixed_sessions=args.fixed_sessions)
    widths, metadata = matched_packages(args.folders, inspector, "forward", args.compare_workers)
    manifest = json.loads((args.folders[0]/"package/muxrt_model.json").read_bytes())
    capacity, vocab = manifest["targets"]["cuda"]["worker_options"]["graph"]["nodes"][-1]["shape"]
    if args.width_workloads:
        panel = json.loads(args.width_workloads.read_bytes())
        bursts = width_workloads(panel, capacity)
        metadata["workloads_sha256"] = digest(panel)
    else:
        # Preserve the standalone short-request benchmark for older callers.
        bursts = [dict(prompt_lengths=[3, 4, 1, 7, 11, 4, 5, 6], generated=16),
                  dict(prompt_lengths=[8, 9, 16, 17, 2, 5, 6, 1], generated=8)]
    device = CudaDevice(args.host)
    if args.fixed_sessions is not None:
        metadata.update(scheduler=scheduler, device_sha256=hashlib.sha256(device.queue.encode()).hexdigest())
    commands = [[args.host, "run", f/"deploy.json"] for f in args.folders]
    checks = [diagnostic(cmd, env, vocab=vocab) for cmd in commands]
    if len({h for h, _, _ in checks}) != 1 or any(
            not (observed == 0 if width == 1 else 2 <= observed <= width)
            for width, (_, shared, _) in zip(widths, checks, strict=True) for observed in shared.values()):
        raise ValueError(f"logit mismatch or missing grouped calls {checks}")
    workloads = []
    for burst in bursts:
        lengths, count = burst["prompt_lengths"], burst["generated"]
        workloads.append((jobs(lengths, count, vocab=vocab), len(lengths), count, burst))
    trials = paired(commands, env, outputs, workloads)
    for trial in trials:
        trial["binding_widths"] = [binding_widths(cmd, env, trial, vocab=vocab) for cmd in commands]
    print(json.dumps(dict(**metadata, host_sha256=sha(args.host), hardware=device.hardware,
                          widths=widths, diagnostic_sha256=checks[0][0],
                          shared_requests=[d for _, d, _ in checks],
                          diagnostic_operator_widths=[c for _, _, c in checks],
                          operator_widths=weakest_burst(trials), trials=trials), indent=2))


if __name__ == "__main__":
    main()
