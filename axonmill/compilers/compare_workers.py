"""Audit matched forward replays with reversed worker or plan order at fixed width."""
import argparse
import json
from pathlib import Path

from .select_decoder import decoder_metrics, measure, mixed_launches, tokens
from .select_batch import digest, paired_metrics, verify_bindings


def compare_decoder(first, reverse):
    """Compare two SDK replays on identical prompts with reversed worker slots."""
    keys = ("hardware", "host_sha256", "sdk_sha256", "graph_sha256", "weights_sha256",
            "files_sha256", "diagnostic", "session_mib", "token_start")
    if (any(first[key] != reverse[key] for key in keys) or
            first["reports"].keys() != reverse["reports"].keys()):
        raise ValueError("decoder deployment or workload changed")
    for key in ("host_sha256", "sdk_sha256", "graph_sha256", "weights_sha256"):
        digest(first[key])
    files = first["files_sha256"]
    digest(files["muxrt_model.json"])
    if files["weights.bin"] != first["weights_sha256"]:
        raise ValueError("inconsistent decoder weight digest")
    workers = first["workers_sha256"]
    old, new = digest(workers["baseline"]), digest(workers["candidate"])
    if (old == new or len(workers) != 2 or
            reverse["workers_sha256"] != dict(baseline=new, candidate=old)):
        raise ValueError("expected reversed decoder workers")
    for report in (first, reverse):
        if (report["task"] != "decoder-worker-comparison" or
                not isinstance(report["hardware"], str) or not report["hardware"].strip() or
                type(report["session_mib"]) is not int or report["session_mib"] < 1 or
                type(report["token_start"]) is not int or report["token_start"] < 0):
            raise ValueError("invalid decoder environment")
    return paired_decoder(first, reverse, keys)


def compare_graphs(first, reverse, peer, peer_reverse):
    """Require the same worker change and output on two distinct decoder graphs."""
    primary = compare_decoder(first, reverse)
    other = compare_decoder(peer, peer_reverse)
    for k in ("hardware", "host_sha256", "sdk_sha256", "weights_sha256", "workers_sha256",
              "diagnostic", "token_start", "token_period", "capacity"):
        if primary.get(k) != other.get(k):
            raise ValueError(f"unmatched graph comparisons at {k}")
    if (primary["graph_sha256"] == other["graph_sha256"] or
            primary["files_sha256"]["muxrt_model.json"] == other["files_sha256"]["muxrt_model.json"]):
        raise ValueError("expected distinct decoder graphs and manifests")
    if first["reports"].keys() != peer["reports"].keys():
        raise ValueError("different prompt lengths")
    for length, panel in first["reports"].items():
        if any(panel[k] != peer["reports"][length][k] for k in ("ids", "top8_sha256")):
            raise ValueError("different graph outputs")
    repeated = {phase: primary["repeated_improvement"][phase] and other["repeated_improvement"][phase]
                for phase in ("prefill", "decode")}
    return dict(primary=primary, peer=other, repeated_improvement=repeated)


def compare_plans(first, reverse):
    """Only the physical plans change slots. Keep the engine and workload fixed."""
    keys = ("hardware", "host_sha256", "sdk_sha256", "logical_sha256", "files_sha256",
            "diagnostic", "token_start", "batch_size")
    if (any(first[key] != reverse[key] for key in keys) or
            first["reports"].keys() != reverse["reports"].keys()):
        raise ValueError("decoder deployment or workload changed")
    swapped = ("plans_sha256", "session_mib", "physical_nodes")
    for report in (first, reverse):
        if (report["batch_size"] != 1 or type(report["token_start"]) is not int or report["token_start"] < 0
                or len(report["physical_nodes"]) != 2 or any(
                    set(nodes) != {"prefill", "decode"} or any(type(n) is not int or n < 1 for n in nodes.values())
                    for nodes in report["physical_nodes"])):
            raise ValueError("invalid decoder plan comparison")
    if any(first[key] != reverse[key][::-1] for key in swapped):
        raise ValueError("expected reversed physical plans")
    return paired_decoder(first, reverse, keys+swapped, measure)


def paired_decoder(first, reverse, keys, metrics=decoder_metrics):
    forward = metrics(first, check_medians=True)
    backward = metrics(reverse, reverse=True, check_medians=True)
    if any(first.get(k) != reverse.get(k) for k in ("token_period", "capacity")):
        raise ValueError("changed cyclic decoder workload")
    if "token_period" in first:
        keys += ("token_period", "capacity")
    for length, panel in first["reports"].items():
        if first["token_start"] + min(int(length), first.get("token_period", int(length))) > first["diagnostic"]["width"]:
            raise ValueError("prompt outside decoder vocabulary")
        if any(panel[key] != reverse["reports"][length][key] for key in ("ids", "top8_sha256")):
            raise ValueError("changed decoder output")
    repeated = {phase: all(r[phase]["speedup"] > 1 and r[phase]["wins"]*2 > r[phase]["pairs"]
                           for trial in (forward, backward) for r in trial.values())
                for phase in ("prefill", "decode")}
    return dict(**{k: first[k] for k in keys}, workers_sha256=first["workers_sha256"],
                repeated_improvement=repeated, forward=forward, reverse=backward)


def bind_activity(comparison, control, candidate):
    """Attribute separate profiling probes to the plans in a verified SDK comparison."""
    if "plans_sha256" not in comparison:
        raise ValueError("activity binding requires a decoder plan comparison")
    files = comparison["files_sha256"]
    for index, report in enumerate((control, candidate)):
        expected = dict(hardware=comparison["hardware"], host_sha256=comparison["host_sha256"],
                        plan_sha256=comparison["plans_sha256"][index], worker_sha256=files["worker"],
                        weights_sha256=files["weights.bin"])
        for key, value in expected.items():
            if report.get(key) != value:
                raise ValueError(f"activity differs from SDK comparison at {key}")
        digest(report["graph_sha256"])
        for key in ("prompt_tokens", "decode_steps", "measured_requests"):
            if type(report[key]) is not int or report[key] < 1:
                raise ValueError(f"invalid activity {key}")
        tokens(report["generated"], report["decode_steps"]+1, comparison["diagnostic"]["width"])
    for key in ("prompt_tokens", "decode_steps", "measured_requests", "generated"):
        if control[key] != candidate[key]:
            raise ValueError(f"activity probes differ at {key}")
    return dict(prompt_tokens=control["prompt_tokens"], decode_steps=control["decode_steps"],
                measured_requests=control["measured_requests"], generated=control["generated"],
                plans=[dict(plan_sha256=r["plan_sha256"], graph_sha256=r["graph_sha256"],
                            prefill=r["prefill"]["mean_request"], decode=r["decode"]["mean_request"])
                       for r in (control, candidate)])


def routed_trials(report, width):
    route = report["route"]
    selected = route["lengths"]
    if (route["schema"] != "decoder-shared-batch-v1" or type(route["batch_size"]) is not int
            or not isinstance(selected, list) or not selected
            or any(type(n) is not int or n < 1 for n in selected) or len(set(selected)) != len(selected)):
        raise ValueError("invalid projection route")
    for trial in report["trials"]:
        lengths = trial["lengths"]
        if not set(selected) < set(lengths) or len(trial["checks"]) != 2:
            raise ValueError("expected both profiles on both workers")
        profiles = ["candidate" if n in selected else "control" for n in lengths]
        for check in trial["checks"]:
            if (check["lengths"] != lengths or check["profiles"] != profiles or check["generated"] != 17
                    or check["output_sha256"] != trial["output_sha256"]
                    or any(check[k] != route[k] for k in ("hardware", "host_sha256"))):
                raise ValueError("changed route, environment or output")
            if not mixed_launches(check, width, "projection"):
                raise ValueError("missing or invalid mixed projection launches")
        yield dict(trial, prompt_lengths=lengths, generated=17)


def forward_trials(report, expected, width):
    traces = report["shared_requests"]
    if len(traces) != 2 or any(set(t) != {"prefill", "decode"} or
            any(type(v) is not int or not 2 <= v <= width for v in t.values()) for t in traces):
        raise ValueError("missing phase coverage")
    verify_bindings(report)
    for ops in report["operator_widths"]:
        if (ops.keys() != expected
                or {key.partition(".")[0] for key in ops} != {"prefill", "decode"}
                or any(not key.partition(".")[2] or type(value) is not int for key, value in ops.items())):
            raise ValueError("missing operator coverage")
    return report["trials"]


def compare(first, reverse):
    if first["task"] == "decoder-plan-comparison":
        return compare_plans(first, reverse)
    if first["task"] == "decoder-worker-comparison":
        return compare_decoder(first, reverse)
    routed = first["task"] == "routed-worker-comparison"
    task = "routed-worker-comparison" if routed else "forward-worker-comparison"
    if routed:
        if reverse["route"] != first["route"]:
            raise ValueError("changed worker route")
        first, reverse = (dict(r, hardware=r["route"]["hardware"], host_sha256=r["route"]["host_sha256"],
                               widths=[r["route"]["batch_size"]]*2) for r in (first, reverse))
    fields = ("graph_sha256", "weights_sha256", "host_sha256", "diagnostic_sha256")
    for key in fields:
        if digest(first[key]) != reverse[key]:
            raise ValueError(f"changed {key}")
    workers = [digest(value) for value in first["workers_sha256"]]
    if len(workers) != 2 or workers[0] == workers[1] or reverse["workers_sha256"] != workers[::-1]:
        raise ValueError("expected two different workers in opposite order")
    width = first["widths"][0]
    memory = first["session_mib"]
    hardware = first["hardware"]
    if (type(width) is not int or not 2 <= width <= 8 or type(memory) is not int or memory <= 0
            or not isinstance(hardware, str) or not hardware.strip()):
        raise ValueError("invalid replay environment")
    results = []
    workloads = set()
    for panel, report in enumerate((first, reverse)):
        if (report["task"] != task or report["hardware"] != hardware
                or type(report["session_mib"]) is not int or report["session_mib"] != memory
                or report["widths"] != [width, width] or any(type(w) is not int for w in report["widths"])):
            raise ValueError("changed worker comparison environment")
        trials = (list(routed_trials(report, width)) if routed else
                  forward_trials(report, first["operator_widths"][0].keys(), width))
        if len(trials) != len(first["trials"]):
            raise ValueError("different burst count")
        for i, trial in enumerate(trials):
            lengths, count = trial["prompt_lengths"], trial["generated"]
            if (not isinstance(lengths, list) or not lengths or type(count) is not int or count < 2
                    or any(type(n) is not int or n <= 0 for n in lengths)):
                raise ValueError("invalid burst")
            identity = dict(prompt_lengths=lengths, generated=count, output_sha256=digest(trial["output_sha256"]))
            if not panel:
                workloads.add((tuple(lengths), count))
                results.append(dict(**identity, measurements=[]))
            elif any(results[i][k] != v for k, v in identity.items()):
                raise ValueError("changed workload or output")
            orders = trial["orders"]
            if len(orders) % 2 or any(order != [j%2, 1-j%2] or any(type(x) is not int for x in order)
                                      for j, order in enumerate(orders)):
                raise ValueError("expected alternating pairs")
            samples = trial["burst_ms"]
            if panel:
                samples = samples[::-1]
                orders = [[1-j for j in order] for order in orders]
            gain, wins = paired_metrics(samples, orders, 2)[1]
            results[i]["measurements"].append(dict(speedup=gain, wins=wins, pairs=len(orders)))
    if len(workloads) < 2:
        raise ValueError("need two distinct workloads")
    improved = all(m["speedup"] > 1 and m["wins"]*2 > m["pairs"]
                   for row in results for m in row["measurements"])
    if routed:
        fields += ("route",)
    return dict(**{k: first[k] for k in fields}, hardware=hardware, workers_sha256=workers,
                width=width, session_mib=memory, repeated_improvement=improved, trials=results)


def compare_executors(first, reverse, mixed, mixed_reverse):
    """Require one worker change to survive fixed and routed workloads."""
    if first["task"] != "forward-worker-comparison" or mixed["task"] != "routed-worker-comparison":
        raise ValueError("expected fixed and routed worker comparisons")
    fixed = compare(first, reverse)
    routed = compare(mixed, mixed_reverse)
    for key in ("weights_sha256", "workers_sha256", "host_sha256", "hardware", "width", "diagnostic_sha256"):
        if fixed[key] != routed[key]:
            raise ValueError(f"unmatched executor panels at {key}")
    return dict(fixed=fixed, routed=routed,
                repeated_improvement=fixed["repeated_improvement"] and routed["repeated_improvement"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("reverse", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--routed", type=Path, nargs=2, metavar=("FIRST", "REVERSE"),
                      help="also require improvement on mixed-plan replays")
    mode.add_argument("--peer-graph", type=Path, nargs=2, metavar=("FIRST", "REVERSE"),
                      help="require the same decoder worker change across distinct graph packages")
    mode.add_argument("--activity", type=Path, nargs=2, metavar=("CONTROL", "CANDIDATE"),
                        help="bind two independent activity reports to verified decoder plans")
    args = parser.parse_args()
    reports = [json.loads(path.read_bytes()) for path in (args.first, args.reverse, *(args.routed or args.peer_graph or []))]
    evaluate = compare_executors if args.routed else compare_graphs if args.peer_graph else compare
    result = evaluate(*reports)
    if args.activity:
        result["activity"] = bind_activity(result, *(json.loads(path.read_bytes()) for path in args.activity))
    print(json.dumps(result, indent=2, allow_nan=False))
