"""Grouped decoder requests for the device-bound graph comparison."""
import json
import subprocess
from time import perf_counter_ns

from .batch import burst_identity, digest
from .wire import outputs, receive


def validate(panels):
    seen = set()
    profiles = {}
    for key, panel in panels.items():
        profiles[key] = []
        for case in panel:
            if (set(case) != {"prompts", "generated"} or type(case["generated"]) is not int
                    or case["generated"] < 2 or not isinstance(case["prompts"], list)
                    or len(case["prompts"]) < 2):
                raise ValueError("expected grouped prompts and at least two generated tokens")
            for prompt in case["prompts"]:
                if (not isinstance(prompt, list) or not prompt or tuple(prompt) in seen
                        or any(type(i) is not int or i < 0 for i in prompt)):
                    raise ValueError("invalid or repeated prompt")
                seen.add(tuple(prompt))
            profiles[key].append(dict(lengths=list(map(len, case["prompts"])), generated=case["generated"]))
    if profiles["screen"] != profiles["holdout"] or len({digest(x) for x in profiles["screen"]}) < 2:
        raise ValueError("expected matching panels of distinct burst profiles")
    return profiles["screen"]


def inspect(folders, profiles, scheduler=None, *, matrix=False):
    maximum = max(max(p["lengths"])+(0 if matrix else p["generated"]-1) for p in profiles)
    artifacts = {name: burst_identity(folder, maximum, scheduler=scheduler, matrix=matrix) for name, folder in folders.items()}
    keys = ("graph_sha256", "weights_sha256", "worker_sha256", "slot_mib")
    if (artifacts["original"]["width"] != 1
            or len({a["width"] for a in artifacts.values()}) != len(artifacts)
            or len({tuple(a[k] for k in keys) for a in artifacts.values()}) != 1):
        raise ValueError("expected distinct widths for the same graph starting at one")
    return artifacts


def wire(case, trace=False):
    return b"".join((json.dumps(dict(id=str(i), model="graph", task="forward", trace=trace,
                                    input=dict(token_ids=prompt, max_new_tokens=case["generated"])))+"\n").encode()
                    for i, prompt in enumerate(case["prompts"]))


def exchange(proc, packet, case):
    size = len(case["prompts"])
    rows, elapsed, times = collect(proc, packet, size)
    return outputs(rows, size, case["generated"]), elapsed, times


def collect(proc, packet, size):
    start = perf_counter_ns()
    proc.stdin.write(packet)
    proc.stdin.flush()
    rows, times = [], []
    for _ in range(size):
        reply, stamp = receive(proc)
        rows.append(reply)
        times.append(stamp-start)
    return rows, times[-1], times


def bindings(command, env, case, expected):
    """Trace separately so instrumentation cannot affect timed requests."""
    data = subprocess.check_output(command, input=wire(case, True), timeout=90,
                                   env=dict(env, MUXRT_MEASURE_WORKER_STEPS="bindings"))
    rows = list(map(json.loads, data.splitlines()))
    if outputs(rows, len(case["prompts"]), case["generated"]) != expected:
        raise ValueError("instrumented replay changed output")
    peaks = dict(prefill=0, decode=0)
    for row in rows:
        phases = [step["phase"] for step in row["trace"]]
        turns = case["generated"]-1
        if len(phases) <= turns or phases != ["prefill"]*(len(phases)-turns)+["decode"]*turns:
            raise ValueError("incomplete phase trace")
        for step in row["trace"]:
            phase = step["phase"]
            for op in step["resources"]["operators"]:
                peaks[phase] = max(peaks[phase], op.get("projection_requests", 0), op.get("token_requests", 0))
    return peaks
