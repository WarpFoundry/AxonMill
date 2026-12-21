"""Audit a warm server ABBA experiment against the original isolated decoder IDs."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median

from .resident_graphs import compare, digest, positive, read, tokens


def plans(binding, tasks, deployments):
    separate, shared = deployments
    if len(tasks) != 2 or set(tasks) != set(separate) or set(shared) != {"graph-group"}:
        raise ValueError("wrong deployment tasks")
    group = shared["graph-group"]
    worker = digest(group["files"]["worker"])
    if positive(group["sessions"]) != 2:
        raise ValueError("unexpected group capacity")
    for i, task in enumerate(tasks):
        model = binding["models"]["ab"[i]]
        row = separate[task]
        if (positive(row["sessions"]) != 1 or row["reserved_mib"] != model["peak_mib"]
                or row["files"]["worker"] != worker or row["files"]["weights.bin"] != model["weights_sha256"]
                or group["files"][f"weights{i}.bin"] != model["weights_sha256"]):
            raise ValueError("unmatched worker, weights or capacity")
    for row in [*separate.values(), group]:
        digest(row["files"]["muxrt_model.json"])
    return sum(r["reserved_mib"] for r in separate.values()), positive(group["reserved_mib"])


def panel(binding, tasks, trial, shared, reserved):
    memory = []
    for key in ("before_mib", "after_mib"):
        readings = trial[key]
        total = sum(positive(m) for m in readings)
        if len(readings) != 2-int(shared) or total > reserved:
            raise ValueError("unexpected live worker memory")
        memory.append(total)
    if trial["shared"] is not shared or len(trial["samples"]) < 32 or len(trial["samples"]) % 2:
        raise ValueError("expected ABBA panels with at least 32 pairs")
    times = []
    phases = {task: {"prefill": [], "decode": [], "request": []} for task in tasks}
    last_turn = last_end = -1
    for pair in trial["samples"]:
        duration = positive(pair["elapsed_ns"])
        times.append(duration)
        events = []
        if set(pair["responses"]) != set(tasks):
            raise ValueError("missing response")
        for task, name in zip(tasks, "ab", strict=True):
            ref = binding["models"][name]
            response = pair["responses"][task]
            tokens(response["ids"], 17, ref["vocab"])
            steps = response["steps"]
            elapsed = positive(response["elapsed_ns"])
            if (response["ids"] != ref["ids"] or len(steps) != 17 or elapsed > duration
                    or steps != sorted(steps) or (steps[-1][2]-steps[0][1])*1000 > elapsed):
                raise ValueError("invalid reference IDs or request timing")
            phases[task]["prefill"].append((steps[0][2]-steps[0][1])/1000)
            phases[task]["decode"].append(sum(end-start for _, start, end in steps[1:])/1000)
            phases[task]["request"].append(elapsed/1e6)
            events.extend(steps)
        for turn, start, end in sorted(events):
            if positive(turn) <= last_turn or not last_end <= positive(start) < positive(end):
                raise ValueError("overlapping or repeated dispatch")
            last_turn, last_end = turn, end
        if (last_end-min(e[1] for e in events))*1000 > duration:
            raise ValueError("pair shorter than dispatch span")
    return dict(pairs=len(times), observed_mib=memory, generated_per_second=34*len(times)*1e9/sum(times),
                median_ms=median(times)/1e6, p95_ms=sorted(times)[ceil(len(times)*.95)-1]/1e6,
                median_ms_by_task={task: {k: median(v) for k, v in fields.items()}
                                   for task, fields in phases.items()})


def audit(binding, run):
    if (binding["hardware"] != run["hardware"] or binding["length"] != run["length"]
            or binding["token_start"] != run["token_start"] or binding["decode"] != 16):
        raise ValueError("different device or workload")
    tasks = run["tasks"]
    if run["graphs"] != {t: binding["models"][k]["graph_sha256"] for t, k in zip(tasks, "ab", strict=True)}:
        raise ValueError("changed graph plan")
    limits = plans(binding, tasks, run["plans"])
    panels = [panel(binding, tasks, trial, shared, limits[shared])
              for trial, shared in zip(run["trials"], (False, True, True, False), strict=True)]
    if len({p["pairs"] for p in panels}) != 1:
        raise ValueError("unequal panel sizes")
    ratios = []
    for a, b in ((panels[0], panels[1]), (panels[3], panels[2])):
        slower = [f"{t}.{k}" for t in tasks for k, ms in a["median_ms_by_task"][t].items()
                  if b["median_ms_by_task"][t][k] > ms]
        ratios.append(dict(throughput=b["generated_per_second"]/a["generated_per_second"],
                           median=a["median_ms"]/b["median_ms"], p95=a["p95_ms"]/b["p95_ms"],
                           saved_mib=min(a["observed_mib"])-max(b["observed_mib"]), regressions=slower))
    return dict(hardware=binding["hardware"], host_sha256=digest(run["host_sha256"]),
                worker_sha256=run["plans"][1]["graph-group"]["files"]["worker"],
                length=run["length"], reserved_mib=limits, panels=panels, comparisons=ratios,
                consistent_memory_saving=all(r["saved_mib"] > 0 for r in ratios),
                consistent_speedup=all(not r["regressions"] and min(r["throughput"], r["median"], r["p95"]) > 1
                                       for r in ratios))


def repeat(binding, first, second):
    # Early captures have the exact resolved manifest hashes, but lack the
    # normalized scalar graph hashes. Join only on the full common binding.
    def identity(run):
        return {k: v for k, v in run.items() if k not in ("trials", "graphs")}
    if identity(first) != identity(second):
        raise ValueError("changed service binding")
    a = audit(binding, {"graphs": second["graphs"], **first})
    b = audit(binding, second)
    if a["panels"][0]["pairs"] != b["panels"][0]["pairs"]:
        raise ValueError("changed service sample size")
    return dict(first=a, second=b, joined_graphs="graphs" not in first,
                consistent_memory_saving=a["consistent_memory_saving"] and b["consistent_memory_saving"],
                consistent_speedup=a["consistent_speedup"] and b["consistent_speedup"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plain", "reduced", "service"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--first", type=Path)
    args = parser.parse_args()
    binding = compare(read(args.plain), read(args.reduced))["binding"]
    run = read(args.service)
    result = repeat(binding, read(args.first), run) if args.first else audit(binding, run)
    print(json.dumps(result, indent=2, allow_nan=False))
