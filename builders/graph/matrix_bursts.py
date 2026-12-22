"""Mixed-length matrix requests for deployment comparison."""
from functools import partial
import json
import math
import subprocess

from .batch import digest
from . import graph_bursts

inspect = partial(graph_bursts.inspect, matrix=True)


def validate(panels, graph):
    low, high = graph["row_range"]
    limit = graph.get("max_iterations")
    fields = {"matrices", "iterations"} if limit else {"matrices"}
    columns = graph["nodes"][0]["shape"][1]
    seen, profiles = set(), {}
    for key, panel in panels.items():
        profiles[key] = []
        covered, turns = set(), set()
        for case in panel:
            if set(case) != fields or not isinstance(case["matrices"], list):
                raise ValueError("expected a simultaneous matrix group")
            lengths = []
            for values in case["matrices"]:
                if (not isinstance(values, list) or len(values) % columns
                        or not low <= len(values)//columns <= high
                        or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
                        or tuple(values) in seen):
                    raise ValueError("invalid or repeated matrix")
                seen.add(tuple(values))
                lengths.append(len(values)//columns)
            if len(set(lengths)) < 2:
                raise ValueError("expected mixed matrix lengths")
            profile = dict(lengths=lengths)
            if limit:
                counts = case["iterations"]
                if (not isinstance(counts, list) or len(counts) != len(lengths)
                        or any(type(n) is not int or not 1 <= n <= limit for n in counts)):
                    raise ValueError("invalid iteration counts")
                profile["iterations"] = counts
                turns.update(counts)
            profiles[key].append(profile)
            covered.update(lengths)
        if limit and (1 not in turns or len(turns) < 2):
            raise ValueError("missing one-step or multi-step coverage")
        if not {low, high} <= covered or len(covered) < min(3, high-low+1):
            raise ValueError("missing row coverage")
    if profiles["screen"] != profiles["holdout"] or len({digest(x) for x in profiles["screen"]}) < 2:
        raise ValueError("expected matching panels with distinct matrix profiles")
    return profiles["screen"]


def wire(case, trace=False):
    packet = []
    for i, values in enumerate(case["matrices"]):
        inputs = dict(values=values)
        if "iterations" in case:
            inputs["iterations"] = case["iterations"][i]
        request = dict(id=str(i), model="graph", task="forward", trace=trace, input=inputs)
        packet.append((json.dumps(request, allow_nan=False)+"\n").encode())
    return b"".join(packet)


def outputs(rows, size):
    ids = {row["id"]: row["ok"] for row in rows}
    if len(rows) != size or set(ids) != {str(i) for i in range(size)}:
        raise ValueError("missing or repeated matrix response")
    for answer in ids.values():
        shape, values = answer["shape"], answer["values"]
        if (not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
                or not isinstance(values, list) or len(values) != math.prod(shape)
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
            raise ValueError("invalid matrix response")
    return digest(ids)


def exchange(proc, packet, case):
    size = len(case["matrices"])
    rows, elapsed, times = graph_bursts.collect(proc, packet, size)
    return outputs(rows, size), elapsed, times


def bindings(command, env, case, expected):
    data = subprocess.check_output(command, input=wire(case, True), timeout=90,
                                   env=dict(env, MUXRT_MEASURE_WORKER_STEPS="bindings"))
    rows = list(map(json.loads, data.splitlines()))
    if outputs(rows, len(case["matrices"])) != expected:
        raise ValueError("instrumented replay changed matrix output")
    peak = 0
    for row in rows:
        count = case["iterations"][int(row["id"])] if "iterations" in case else 1
        if len(row["trace"]) != count:
            raise ValueError("unexpected iteration count")
        for i, step in enumerate(row["trace"]):
            ops = step["resources"]["operators"]
            if step["phase"] != "forward" or not ops or ops[0].get("borrowed_state") != ("carry" if i else None):
                raise ValueError("unexpected matrix phase or state")
            for op in ops:
                if op["rows"] != row["ok"]["shape"][0]:
                    raise ValueError("operator extent differs from request")
                peak = max(peak, op.get("projection_requests", 0), op.get("token_requests", 0))
    return dict(forward=peak)
