"""Audit matched forward replays with reversed worker or plan order at fixed width."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from .graph_profile import PROJECTIONS, projection_changes, prompt_blocks
from .select_decoder import decision, decoder_metrics, measure, mixed_launches, same_deployment, tokens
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


def compare_rows(first, reverse):
    """Check a request-only change on one fixed deployment in both orders."""
    keys = ("task", "hardware", "host_sha256", "sdk_sha256", "graph_sha256", "worker_sha256",
            "weights_sha256", "diagnostic", "session_mib", "token_start", "prefill_limit")
    if (any(first[key] != reverse[key] for key in keys)
            or first["reports"].keys() != reverse["reports"].keys()):
        raise ValueError("prefill deployment or workload changed")
    for key in keys:
        if key.endswith("_sha256"):
            digest(first[key])
    start, memory, limit, widths = (first[k] for k in ("token_start", "session_mib", "prefill_limit", "widths"))
    if (first["task"] != "decoder-prefill-comparison" or not isinstance(first["hardware"], str)
            or not first["hardware"].strip() or type(start) is not int or start < 0
            or type(memory) is not int or memory < 1 or type(limit) is not int or not 1 <= limit <= 512
            or len(widths) != 2 or widths[0] == widths[1] or widths != reverse["widths"][::-1]):
        raise ValueError("invalid prefill pair or environment")
    controls = {}
    for report in (first, reverse):
        if ("token_period" in report or "capacity" in report
                or any(type(w) is not int or not 1 <= w <= limit for w in report["widths"])):
            raise ValueError("invalid prefill limit or prompt")
        for length, row in report["reports"].items():
            n = int(length)
            if not 1 <= n <= 262144:
                raise ValueError("invalid prefill length")
            blocks = row["blocks"]
            if (blocks != [prompt_blocks(n, w) for w in report["widths"]]
                    or any(type(x) is not int for block in blocks for x in block)):
                raise ValueError("unexpected prefill block trace")
            if report is first:
                controls[length] = blocks
    if not any(a != b for a, b in controls.values()):
        raise ValueError("no distinct prefill schedules")
    result = paired_decoder(first, reverse, keys)
    diag = result["diagnostic"]
    tokens(diag["prompt_ids"], diag["positions"]-1, diag["width"])
    if diag["prompt_ids"] != list(range(start, start+diag["positions"]-1)):
        raise ValueError("different diagnostic prefix")
    timed = first["reports"].get(str(len(diag["prompt_ids"])))
    if timed is not None and timed["ids"][:2] != diag["ids"]:
        raise ValueError("diagnostic IDs differ from timed IDs")
    return dict(result, widths=widths, blocks=controls)


def compare_graphs(first, reverse, peer, peer_reverse):
    """Require the same worker change and output on two distinct decoder graphs."""
    primary = compare_decoder(first, reverse)
    other = compare_decoder(peer, peer_reverse)
    if ("switch_probe" in primary) != ("switch_probe" in other):
        raise ValueError("different switch probe coverage")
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


def select_plans(first, reverse, holdout, holdout_reverse, budget):
    """Choose one serial plan only after both orders pass on two disjoint workloads."""
    if type(budget) is not int or budget < 1:
        raise ValueError("invalid session budget")
    screen = compare_plans(first, reverse)
    validation = compare_plans(holdout, holdout_reverse)
    same_deployment(first, holdout)
    if first["reports"].keys() & holdout["reports"].keys():
        raise ValueError("overlapping validation lengths")
    ranges = []
    failures = []
    for name, panel, raw in (("screen", screen, first), ("holdout", validation, holdout)):
        start = panel["token_start"]
        period = panel.get("token_period", max(map(int, panel["forward"])))
        if any(start < end and low < start+period for low, end in ranges):
            raise ValueError("overlapping prompt ranges")
        ranges.append((start, start+period))
        diag = panel["diagnostic"]
        count = diag["positions"]-1
        prompt = diag.get("prompt_ids")
        if prompt is None:
            raise ValueError("missing diagnostic prompt")
        tokens(prompt, count, diag["width"])
        if prompt != [start+i%period for i in range(count)]:
            raise ValueError("diagnostic prompt differs from timed prefix")
        if str(count) in raw["reports"] and raw["reports"][str(count)]["ids"][:2] != diag["ids"]:
            raise ValueError("diagnostic IDs differ from timed IDs")
        for order in ("forward", "reverse"):
            for length, phases in panel[order].items():
                for phase, metric in phases.items():
                    block = panel["order_effects"][order][length][phase]
                    if (metric["speedup"] <= 1 or metric["wins"]*2 <= metric["pairs"]
                            or block["block_speedup"] <= 1 or block["block_wins"]*2 <= block["blocks"]):
                        failures.append(dict(panel=name, order=order, length=int(length), phase=phase))
    fits = first["session_mib"][1] <= budget
    return decision(first, budget, int(fits and not failures), failed_measurements=failures,
                    candidate_fits=fits, screen=screen, holdout=validation)


def order_effects(report, reverse):
    """Describe validated ABBA samples without changing strict paired wins."""
    result = {}
    for length, panel in report["reports"].items():
        result[length] = {}
        for phase, field in (("prefill", "first_ms"), ("decode", "next16_ms")):
            times = [s[field] for s in panel["samples"]]
            first, second = times[::2], times[1::2]
            # Each four-request block gives both workers one turn in each slot.
            outer = [a+b for a, b in zip(times[::4], times[3::4], strict=True)]
            inner = [a+b for a, b in zip(times[1::4], times[2::4], strict=True)]
            control, candidate = (inner, outer) if reverse else (outer, inner)
            result[length][phase] = dict(
                second_over_first=median(second)/median(first),
                first_wins=sum(a < b for a, b in zip(first, second, strict=True)),
                block_speedup=median(control)/median(candidate),
                block_wins=sum(a < b for a, b in zip(candidate, control, strict=True)),
                blocks=len(control))
    return result


def switch_effects(samples, reverse=False):
    """Compare immediate repeats after same-session and cross-session turns."""
    if not isinstance(samples, list) or len(samples) != 48:
        raise ValueError("incomplete switch probe")
    # The final warmup is BA, so the first measured A follows another A.
    previous = "baseline"
    for i, sample in enumerate(samples):
        expected = "baseline" if i % 4 in (0, 3) else "candidate"
        if (not isinstance(sample, dict) or type(sample.get("pair")) is not int
                or sample["pair"] != i//2 or sample.get("mode") != expected
                or sample.get("previous") != previous or not isinstance(sample.get("repeat"), dict)):
            raise ValueError("inconsistent switch probe order")
        for turn in (sample, sample["repeat"]):
            for field in ("first_ms", "next16_ms"):
                value = turn.get(field)
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError("invalid switch probe timing")
        previous = sample["mode"]

    result = {}
    for phase, field in (("prefill", "first_ms"), ("decode", "next16_ms")):
        # A same-session slot is a negative control for the cost of the second
        # request itself. Both slot types contain 12 turns per worker.
        def delta(switched):
            return median(s[field] - s["repeat"][field] for s in samples
                          if (s["previous"] != s["mode"]) == switched)

        same, switched = delta(False), delta(True)
        values = [s["repeat"][field] for s in samples]
        control = "candidate" if reverse else "baseline"
        before = [v for v, s in zip(values, samples) if s["mode"] == control]
        after = [v for v, s in zip(values, samples) if s["mode"] != control]
        result[phase] = dict(same_delta_ms=same, switched_delta_ms=switched,
                             excess_ms=switched-same,
                             repeat_second_over_first=median(values[1::2])/median(values[::2]),
                             repeat_speedup=median(before)/median(after),
                             repeat_wins=sum(b < a for a, b in zip(before, after, strict=True)),
                             pairs=len(before))
    return result


def bind_switch_control(comparison, report):
    """Verify one unchanged decoder package in both control conditions."""
    if (comparison["task"] != "decoder-worker-comparison" or "token_period" in comparison
            or not all("switch_probe" in p for p in comparison["reports"].values())
            or report.get("task") != "decoder-switch-control"
            or any(type(report[k]) is not int for k in ("session_mib", "token_start"))
            or report["reports"].keys() != comparison["reports"].keys()
            or any(report[k] != comparison[k] for k in (
                "hardware", "host_sha256", "sdk_sha256", "graph_sha256", "weights_sha256",
                "session_mib", "token_start"))
            or report["worker_sha256"] not in comparison["workers_sha256"].values()
            or report["manifest_sha256"] != comparison["files_sha256"]["muxrt_model.json"]):
        raise ValueError("unmatched switch control")
    result = {}
    for length, panel in report["reports"].items():
        tokens(panel["ids"], 17, comparison["diagnostic"]["width"])
        if panel["ids"] != comparison["reports"][length]["ids"]:
            raise ValueError("different switch control output")
        sides = {name: switch_effects(panel.get(name)) for name in ("single", "dual")}
        result[length] = {phase: dict(
            single_ms=sides["single"][phase]["excess_ms"],
            dual_ms=sides["dual"][phase]["excess_ms"],
            difference_ms=sides["dual"][phase]["excess_ms"]-sides["single"][phase]["excess_ms"])
            for phase in ("prefill", "decode")}
    return dict(worker_sha256=report["worker_sha256"], lengths=result)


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
    diagnostics = {}
    if any("switch_probe" in p for r in (first, reverse) for p in r["reports"].values()):
        diagnostics["switch_probe"] = {
            order: {k: switch_effects(panel.get("switch_probe"), order == "reverse") for k, panel in r["reports"].items()}
            for order, r in (("forward", first), ("reverse", reverse))}
    if "worker_sha256" not in keys:
        keys += ("workers_sha256",)
    return dict(**{k: first[k] for k in keys},
                repeated_improvement=repeated, forward=forward, reverse=backward,
                order_effects=dict(forward=order_effects(first, False), reverse=order_effects(reverse, True)),
                **diagnostics)


def phase_cost(report, phase):
    """Partition the GPU time span without counting inter-step gaps twice."""
    timing = report[phase]["mean_request"]
    kernels = timing["kernel_us"]
    projections = [r for r in report["verified_projections"] if r["phase"] == phase]
    # A changed kernel label must be supported by the independent CUPTI totals.
    for symbol in {r["kernel"] for r in projections}:
        family = symbol.split("<")[0]
        rows = [r for r in projections if r["kernel"] == symbol]
        observed = timing["specializations"].get(symbol, {}) if "<" in symbol else dict(
            kernel_us=kernels.get(symbol), launches=timing["launches"].get(symbol))
        if (family not in PROJECTIONS or not observed or
                any(type(r["launches_per_request"]) is not int or r["launches_per_request"] < 1 for r in rows)
                or observed["launches"] != sum(r["launches_per_request"] for r in rows)
                or not math.isclose(observed["kernel_us"], sum(r["kernel_us_per_request"] for r in rows))):
            raise ValueError("inconsistent projection specialization")
    measured = sum(v for k, v in kernels.items() if k in PROJECTIONS)
    bound = sum(r["kernel_us_per_request"] for r in projections)
    span, idle = timing["span_us"], timing["inter_step_gap_us"]
    if (any(type(x) not in (float, int) or not math.isfinite(x) or x < 0
            for x in (span, idle, *kernels.values())) or measured <= 0
            or not math.isclose(measured, bound) or span < idle+sum(kernels.values())-1e-6):
        raise ValueError("inconsistent phase timing or projection bindings")
    return dict(span_us=span, projection_us=measured, other_kernel_us=sum(kernels.values())-measured,
                inter_step_gap_us=idle, within_step_gap_us=max(0, span-idle-sum(kernels.values())))


def bind_prefill(comparison, control, candidate, before, after):
    """Join fixed-cap ABBA and CUPTI reports to a single-package request sweep."""
    from .select_prefill import measure as external

    if comparison.get("task") != "decoder-prefill-comparison":
        raise ValueError("expected a prefill comparison")
    length = before["prompt_tokens"]
    steps, repeats = before["decode_steps"], before["measured_requests"]
    if (any(type(x) is not int or x < 1 for x in (length, steps, repeats))
            or str(length) not in comparison["blocks"] or max(comparison["widths"]) != comparison["prefill_limit"]):
        raise ValueError("missing measured prefill length or full-width plan")
    tokens(before["generated"], steps+1, comparison["diagnostic"]["width"])
    results = []
    anchor = None
    for i, (report, activity) in enumerate(((control, before), (candidate, after))):
        identity = report["identity"]
        width = comparison["widths"][i]
        if (identity["prefill_rows"] != width or comparison["hardware"].rsplit(", ", 1)[0] != report["hardware"]
                or any(report[k] != comparison[k] for k in ("host_sha256", "sdk_sha256"))
                or any(identity[k] != comparison[k] for k in ("worker_sha256", "weights_sha256"))
                or any(activity[k] != comparison[k] for k in ("host_sha256", "hardware", "worker_sha256", "weights_sha256"))
                or activity["graph_sha256"] != identity["graph_sha256"]
                or activity["prompt_blocks"] != comparison["blocks"][str(length)][i]
                or any(activity[k] != before[k] for k in ("prompt_tokens", "decode_steps", "measured_requests", "generated"))
                or activity["prefill"]["steps"] != repeats*len(activity["prompt_blocks"])
                or activity["decode"]["steps"] != repeats*steps):
            raise ValueError("prefill evidence differs from measured workload")
        if width == comparison["prefill_limit"] and (activity["plan_sha256"] != comparison["graph_sha256"]
                or identity["session_mib"] != comparison["session_mib"]):
            raise ValueError("different deployed prefill plan")
        key, metrics = external(report, length)
        if anchor is not None and key != anchor:
            raise ValueError("external prefill inputs, outputs or runtime changed")
        anchor = key
        results.append(dict(plan_sha256=digest(activity["plan_sha256"]), session_mib=identity["session_mib"],
                            external=metrics, prefill=phase_cost(activity, "prefill"), decode=phase_cost(activity, "decode")))
    return dict(prompt_tokens=length, decode_steps=steps, measured_requests=repeats, profiles=results)


def bind_activity(comparison, control, candidate):
    """Bind independent GPU traces to either two plans or two workers."""
    files = comparison["files_sha256"]
    same_worker = "plans_sha256" in comparison
    if same_worker:
        pairs = [(p, files["worker"]) for p in comparison["plans_sha256"]]
    else:
        # The SDK's historical graph_sha256 field identifies the normalized physical plan.
        pairs = [(comparison["graph_sha256"], comparison["workers_sha256"][slot])
                 for slot in ("baseline", "candidate")]
    for report, (plan, worker) in zip((control, candidate), pairs, strict=True):
        expected = dict(hardware=comparison["hardware"], host_sha256=comparison["host_sha256"],
                        plan_sha256=plan, worker_sha256=worker, weights_sha256=files["weights.bin"])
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
    if not same_worker:
        if any(r["phase"] not in ("prefill", "decode") for report in (control, candidate)
               for r in report["verified_projections"]):
            raise ValueError("unknown projection phase")
        if control["graph_sha256"] != candidate["graph_sha256"]:
            raise ValueError("worker activity changed graph_sha256")
        if str(control["prompt_tokens"]) not in comparison["forward"]:
            raise ValueError("unmeasured SDK prompt length")
        return dict(prompt_tokens=control["prompt_tokens"], decode_steps=control["decode_steps"],
                    measured_requests=control["measured_requests"], generated=control["generated"],
                    graph_sha256=control["graph_sha256"], plan_sha256=control["plan_sha256"],
                    changes=projection_changes(control, candidate),
                    workers=[dict(worker_sha256=r["worker_sha256"], prefill=phase_cost(r, "prefill"),
                                  decode=phase_cost(r, "decode")) for r in (control, candidate)])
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
    if first["task"] == "decoder-prefill-comparison":
        return compare_rows(first, reverse)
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
                        help="bind two independent activity reports to verified decoder plans or workers")
    mode.add_argument("--prefill-evidence", type=Path, nargs=4,
                      metavar=("BASE_ABBA", "TRIAL_ABBA", "BASE_GPU", "TRIAL_GPU"),
                      help="bind fixed-plan external and kernel measurements to a request-only sweep")
    mode.add_argument("--plan-holdout", type=Path, nargs=2, metavar=("FIRST", "REVERSE"),
                      help="select a serial plan with independent lengths and token ranges in both orders")
    parser.add_argument("--max-session-mib", type=int, help="session budget for --plan-holdout")
    parser.add_argument("--switch-control", type=Path,
                        help="match one- and two-process control timings to the first worker pair")
    args = parser.parse_args()
    if bool(args.plan_holdout) != (args.max_session_mib is not None):
        parser.error("--plan-holdout and --max-session-mib must be supplied together")
    if args.switch_control and (args.routed or args.plan_holdout or args.prefill_evidence):
        parser.error("--switch-control requires a decoder worker comparison")
    reports = [json.loads(path.read_bytes()) for path in (args.first, args.reverse, *(args.routed or args.peer_graph or args.plan_holdout or []))]
    evaluate = compare_executors if args.routed else compare_graphs if args.peer_graph else compare
    result = select_plans(*reports, args.max_session_mib) if args.plan_holdout else evaluate(*reports)
    if args.switch_control:
        result["switch_control"] = bind_switch_control(reports[0], json.loads(args.switch_control.read_bytes()))
    if args.prefill_evidence:
        result["evidence"] = bind_prefill(result, *(json.loads(p.read_bytes()) for p in args.prefill_evidence))
    if args.activity:
        if result.get("task") == "decoder-prefill-comparison":
            parser.error("use --prefill-evidence for a prefill comparison")
        result["activity"] = bind_activity(result, *(json.loads(path.read_bytes()) for path in args.activity))
    print(json.dumps(result, indent=2, allow_nan=False))
