"""Screen a single-stream decoder plan on separate first-ID and next-16 timings."""
import argparse
import json
from pathlib import Path
from statistics import median

from .select_batch import digest, paired_metrics


def tokens(values, count, vocab):
    if (not isinstance(values, list) or len(values) != count
            or any(type(i) is not int or not 0 <= i < vocab for i in values)):
        raise ValueError("invalid generated IDs")


def measure(report, *, reverse=False, check_medians=False):
    width = report.get("batch_size", 1)
    if type(width) is not int or not 1 <= width <= 8:
        raise ValueError("invalid decoder batch width")
    if report["task"] != "decoder-plan-comparison":
        raise ValueError("expected a fixed-worker decoder plan comparison")
    if not isinstance(report["hardware"], str) or not report["hardware"].strip():
        raise ValueError("missing hardware")
    for key in ("host_sha256", "sdk_sha256", "logical_sha256"):
        digest(report[key])
    worker = digest(report["files_sha256"]["worker"])
    digest(report["files_sha256"]["weights.bin"])
    if report["workers_sha256"] != dict(baseline=worker, candidate=worker):
        raise ValueError("different decoder workers")
    plans = [digest(value) for value in report["plans_sha256"]]
    memory = report["session_mib"]
    if (len(plans) != 2 or plans[0] == plans[1] or len(memory) != 2
            or any(type(m) is not int or m < 1 for m in memory)):
        raise ValueError("invalid plan identities or reservations")
    return decoder_metrics(report, reverse=reverse, check_medians=check_medians)


def decoder_metrics(report, *, reverse=False, check_medians=False):
    """Validate the diagnostic and recompute both phases in control-first order."""
    diag = report["diagnostic"]
    vocab = diag["width"]
    if type(vocab) is not int or vocab < 8:
        raise ValueError("invalid diagnostic vocabulary")
    limit = vocab
    if "token_period" in report:
        period, capacity = report["token_period"], report.get("capacity")
        start = report.get("token_start")
        if (type(period) is not int or period <= 0 or type(start) is not int or start < 0
                or start+period > vocab or type(capacity) is not int or not 17 <= capacity <= 262144):
            raise ValueError("invalid cyclic prompt range or capacity")
        limit = capacity-16
    tokens(diag["ids"], 2, vocab)
    digest(diag["logits_sha256"])
    metrics = {}
    for key, panel in report["reports"].items():
        length = int(key)
        if str(length) != key or not 1 <= length <= limit:
            raise ValueError("invalid prompt length")
        tokens(panel["ids"], 17, vocab)
        digest(panel["top8_sha256"])
        samples = panel["samples"]
        if len(samples) != 48:
            raise ValueError("expected 24 measured pairs")
        orders, rows = [], [[], []]
        for pair in range(24):
            order = [pair % 2, 1-pair % 2]
            for i, sample in zip(order, samples[2*pair:2*pair+2], strict=True):
                if (type(sample["pair"]) is not int or sample["pair"] != pair
                        or sample["mode"] != ("baseline", "candidate")[i]):
                    raise ValueError("invalid paired decoder order")
                rows[i].append(sample)
            orders.append(order)
        metrics[key] = {}
        for phase, field in (("prefill", "first_ms"), ("decode", "next16_ms")):
            values = [[row[field] for row in group] for group in rows]
            measured = values[::-1] if reverse else values
            sequence = [[1-i for i in order] for order in orders] if reverse else orders
            gain, wins = paired_metrics(measured, sequence, 2)[1]
            if check_medians:
                for mode, times in zip(("baseline", "candidate"), values, strict=True):
                    value = panel["medians"][mode][field]
                    if type(value) not in (int, float) or value != median(times):
                        raise ValueError("reported median differs from decoder samples")
            metrics[key][phase] = dict(speedup=gain, wins=wins, pairs=len(orders))
    if (len(metrics) < 2 or type(diag["positions"]) is not int
            or diag["positions"] != 1+min(16, max(map(int, metrics)))):
        raise ValueError("incomplete decoder diagnostics or panel")
    if "token_period" in report and period > max(map(int, metrics)):
        raise ValueError("unused cyclic prompt IDs")
    return metrics


def same_deployment(screen, panel):
    for key in ("hardware", "host_sha256", "sdk_sha256", "logical_sha256", "files_sha256",
                "plans_sha256", "session_mib", "physical_nodes"):
        if screen[key] != panel[key]:
            raise ValueError(f"changed {key} across decoder panels")
    if ("device_reservation" in screen) != ("device_reservation" in panel) or (
            screen.get("device_reservation") != panel.get("device_reservation")):
        raise ValueError("changed device reservation across decoder panels")
    if any(screen.get(k) != panel.get(k) for k in ("token_period", "capacity")):
        raise ValueError("different cyclic prompt settings")
    if screen.get("batch_size", 1) != panel.get("batch_size", 1):
        raise ValueError("different decoder batch widths")
    if screen["diagnostic"]["width"] != panel["diagnostic"]["width"]:
        raise ValueError("different vocabularies")


def improved(metric):
    return metric["speedup"] > 1 and metric["wins"] * 2 > metric["pairs"]


def faster(panel):
    return all(improved(m) for m in panel.values())


def device_cost(report, sessions, copies, limit):
    """Charge once per worker and reserve independent work for every lane."""
    grant = report.get("device_reservation")
    if "device_reservation" not in report and limit is None:
        return {}  # Historical measurements can still be replayed offline.
    if (not isinstance(grant, dict) or set(grant) != {"resident_mib", "work_mib"}
            or any(type(n) is not int or n <= 0 for n in grant.values())
            or limit is not None and (type(limit) is not int or limit <= 0)):
        raise ValueError("invalid device reservation or budget")
    total = sessions + copies * (grant["resident_mib"] + report.get("batch_size", 1) * grant["work_mib"])
    return dict(device_reservation=grant, total_device_mib=total,
                max_device_mib=total if limit is None else limit)


def decision(evidence, budget, index, *, shared=None, **details):
    """Bind a final choice to the screened host, artifacts and admission width."""
    width = evidence.get("batch_size", 1)
    memory = evidence["session_mib"]
    total = width * (max(memory) if shared else memory[index])
    if type(budget) is not int or total > budget:
        raise ValueError("no qualified decoder plan within budget")
    cost = device_cost(evidence, total, 1, evidence.get("max_device_mib"))
    if cost and cost["total_device_mib"] > cost["max_device_mib"]:
        raise ValueError("selected decoder exceeds device budget")
    return dict(**cost, schema="graph-routed-plan-v1" if width > 1 else "graph-plan-v1",
                batch_size=width, max_session_mib=budget, total_session_mib=total,
                graph_sha256=shared or evidence["plans_sha256"][index],
                hardware=evidence["hardware"], host_sha256=evidence["host_sha256"],
                worker_sha256=evidence["files_sha256"]["worker"],
                weights_sha256=evidence["files_sha256"]["weights.bin"],
                selected="shared" if shared else ("control", "candidate")[index], **details)


def screen_lengths(panels, rounds):
    """Keep both pooled and order-specific gates for every exact prompt size."""
    source = panels[0]
    nodes = source["physical_nodes"]
    if (not isinstance(nodes, list) or len(nodes) != 2 or any(
            not isinstance(plan, dict) or type(plan.get(phase)) is not int or plan[phase] < 1
            for plan in nodes for phase in ("prefill", "decode"))):
        raise ValueError("incomplete decoder phases")
    results = {}
    for key in source["reports"]:
        phases = {}
        for phase, field in (("prefill", "first_ms"), ("decode", "next16_ms")):
            groups = {}
            for label, parity in (("pooled", None), ("control_first", 0), ("candidate_first", 1)):
                ratios, wins = [], []
                for panel, metrics in zip(panels, rounds, strict=True):
                    if parity is None:
                        ratios.append(metrics[key][phase]["speedup"])
                        wins.append(metrics[key][phase]["wins"])
                        continue
                    # measure() already verified the 24 alternating pairs.
                    rows = panel["reports"][key]["samples"]
                    control = [r[field] for r in rows if r["mode"] == "baseline"][parity::2]
                    trial = [r[field] for r in rows if r["mode"] == "candidate"][parity::2]
                    ratios.append(median(control) / median(trial))
                    wins.append(sum(b < a for a, b in zip(control, trial, strict=True)))
                groups[label] = dict(speedup=min(ratios), wins=min(wins),
                                     pairs=24 if parity is None else 12)
            phases[phase] = groups
        rejected = [f"{phase}.{order}" for phase, groups in phases.items()
                    for order, metric in groups.items() if not improved(metric)]
        results[key] = dict(phases=phases, rejected=rejected)
    return dict(schema="decoder-screen-v1", panels=len(panels), results=results,
                plans_sha256=list(source["plans_sha256"]), physical_nodes=nodes,
                hardware=source["hardware"], host_sha256=source["host_sha256"],
                batch_size=source.get("batch_size", 1))


def route(screen, holdout, budget, *, additional=(), shared_worker=False, unanimous=False,
          fallback_control=False, shared_attention=False, max_device_mib=None):
    """Offer exact lengths only after independent prompts pass both phase gates."""
    rounds = []
    intervals = []
    panels = (screen, holdout, *additional)
    for panel in panels:
        metrics = measure(panel)
        same_deployment(screen, panel)
        if metrics.keys() != screen["reports"].keys():
            raise ValueError("route panels must cover the same lengths")
        start = panel.get("token_start")
        if type(start) is not int or start < 0:
            raise ValueError("missing prompt range")
        end = start + panel.get("token_period", max(map(int, metrics)))
        if end > panel["diagnostic"]["width"] or any(start < b and a < end for a, b in intervals):
            raise ValueError("invalid or overlapping prompt ranges")
        intervals.append((start, end))
        rounds.append(metrics)
    screening = screen_lengths(panels, rounds)
    lengths = sorted(int(n) for n, row in screening["results"].items() if not row["rejected"])
    width = screen.get("batch_size", 1)
    if shared_attention and (not shared_worker or width == 1 or unanimous):
        raise ValueError("shared attention requires per-request multi-session routing")
    if unanimous and (width == 1 or not shared_worker):
        raise ValueError("unanimous routing needs multiple sessions")
    if width > 1 and not shared_worker:
        raise ValueError("multi-session routes require a shared worker")
    total = width * (max if shared_worker else sum)(screen["session_mib"])
    cost = device_cost(screen, total, 1 if shared_worker else 2, max_device_mib)
    reason = None
    if not lengths:
        reason = "no repeated phase improvements, retain control"
    elif type(budget) is not int or budget < total:
        reason = "insufficient session budget for both profiles"
    elif cost and cost["total_device_mib"] > cost["max_device_mib"]:
        reason = "insufficient device budget for both profiles"
    if reason:
        if not fallback_control:
            raise ValueError(reason)
        details = dict(route_device_mib=cost["total_device_mib"]) if cost else {}
        return decision(dict(screen, max_device_mib=max_device_mib), budget, 0, reason=reason,
                        screened_lengths=lengths, screening=screening, route_session_mib=total, **details)
    schema = "decoder-shared-lengths-v1" if shared_worker else "decoder-lengths-v1"
    extra = {}
    if width > 1:
        schema = "decoder-unanimous-v1" if unanimous else "decoder-shared-batch-v1"
        if shared_attention:
            schema = "decoder-attention-v1"
        extra["batch_size"] = width
    return dict(schema=schema, **extra, **cost, lengths=lengths, screening=screening, total_session_mib=total,
                max_session_mib=budget, hardware=screen["hardware"], host_sha256=screen["host_sha256"],
                logical_sha256=screen["logical_sha256"], files_sha256=screen["files_sha256"],
                plans_sha256=screen["plans_sha256"], session_mib=screen["session_mib"])


def profiles_for_batches(lengths, selected, width, batches):
    if not isinstance(batches, list) or not batches:
        raise ValueError("missing opening batches")
    profiles = [None]*len(lengths)
    for batch in batches:
        if not isinstance(batch, list) or not 1 <= len(batch) <= width:
            raise ValueError("invalid opening width")
        if any(type(i) is not int or not 0 <= i < len(lengths) for i in batch):
            raise ValueError("invalid opening index")
        use_candidate = all(lengths[i] in selected for i in batch)
        for i in batch:
            if profiles[i] is not None:
                raise ValueError("duplicate opening index")
            profiles[i] = "candidate" if use_candidate else "control"
    if None in profiles:
        raise ValueError("missing opening index")
    return profiles


def mixed_launches(trial, width, kind):
    """Validate joint launch counts separately from single-profile peaks."""
    field = "mixed_"+kind+"s"
    if field not in trial:
        return 0
    entries = trial[field]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"missing mixed {kind} counts")
    seen = set()
    total = 0
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"phase", "control", "candidate", "launches"}:
            raise ValueError(f"invalid mixed {kind} record")
        a, b, count = entry["control"], entry["candidate"], entry["launches"]
        key = entry["phase"], a, b
        if (entry["phase"] not in ("prefill", "decode")
                or (kind == "attention_tile" and entry["phase"] != "prefill")
                or any(type(n) is not int or n < 1 for n in (a, b, count))
                or a+b > width or a > trial["profiles"].count("control")
                or b > trial["profiles"].count("candidate") or key in seen):
            raise ValueError(f"invalid mixed {kind} coverage")
        seen.add(key)
        total += count
    return total


def qualify(policy, report):
    """Turn a shared route proposal into one locally verifiable deployment."""
    attention = policy["schema"] == "decoder-attention-v1"
    if (policy["schema"] not in ("decoder-shared-lengths-v1", "decoder-shared-batch-v1",
                                 "decoder-unanimous-v1", "decoder-attention-v1")
            or report["task"] != "decoder-shared-bursts-v1"
            or json.dumps(report["policy"], sort_keys=True) != json.dumps(policy, sort_keys=True)):
        raise ValueError("burst replay does not match the screened route")
    shared = digest(report["shared_sha256"])
    if shared in policy["plans_sha256"]:
        raise ValueError("expected a distinct shared plan")
    selected = set(policy["lengths"])
    width = policy.get("batch_size", 1)
    if (type(width) is not int or not 1 <= width <= 8
            or (width > 1) != (policy["schema"] != "decoder-shared-lengths-v1")):
        raise ValueError("invalid shared admission width")
    mixes, metrics, grouped = set(), [], set()
    exercised, joint_attention = set(), set()
    for trial in report["trials"]:
        lengths = trial["prompt_lengths"]
        if (not isinstance(lengths, list) or any(type(n) is not int or n < 1 for n in lengths)
                or not selected.issubset(lengths) or not set(lengths)-selected
                or type(trial["generated"]) is not int or trial["generated"] != 17
                or digest(trial["output_sha256"]) != trial["verified_sha256"]):
            raise ValueError("invalid mixed decoder workload")
        if policy["schema"] == "decoder-unanimous-v1":
            expected = profiles_for_batches(lengths, selected, width, trial.get("opening_batches"))
        else:
            expected = ["candidate" if n in selected else "control" for n in lengths]
        if trial["profiles"] != expected:
            raise ValueError("wrong mixed decoder profiles")
        joint = mixed_launches(trial, width, "projection")
        tiles = mixed_launches(trial, width, "attention_tile")
        tails = mixed_launches(trial, width, "attention_tail")
        if (tiles or tails) and not attention:
            raise ValueError("unexpected cross-plan attention")
        if joint:
            grouped.update(("control", "candidate"))
        if width > 1:
            peaks = trial.get("projection_peaks")
            if (trial.get("serial_sha256") != trial["output_sha256"]
                    or not isinstance(peaks, dict) or set(peaks) != {"control", "candidate"}):
                raise ValueError("missing serial comparison or projection coverage")
            for name, peak in peaks.items():
                limit = min(width, trial["profiles"].count(name))
                if type(peak) is not int or not (peak == 0 or 2 <= peak <= limit):
                    raise ValueError("invalid projection coverage")
                if peak:
                    grouped.add(name)
        mix = tuple(sorted(lengths))
        mixes.add(mix)
        if tiles or tails:
            joint_attention.add(mix)
        # A mixed opening batch may all fall back despite eligible lengths.
        hits = expected.count("candidate")
        if hits:
            exercised.add(mix)
        orders = trial["orders"]
        if len(orders) < 10 or orders != [[i % 2, 1-i % 2] for i in range(len(orders))] or len(orders) % 2:
            raise ValueError("expected balanced alternating pairs")
        gain, wins = paired_metrics(trial["burst_ms"], orders, 2)[1]
        metrics.append(dict(prompt_lengths=lengths, verified_candidate_requests=hits,
                            speedup=gain, wins=wins, pairs=len(orders)))
        if joint:
            metrics[-1]["verified_mixed_launches"] = joint
        if attention:
            metrics[-1].update(verified_attention_tiles=tiles, verified_attention_tails=tails)
    if len(mixes) < 2:
        raise ValueError("need two distinct prompt mixes")
    passed = all(m["speedup"] > 1 and 2*m["wins"] > m["pairs"] for m in metrics)
    if attention and len(joint_attention) < 2:
        passed = False
    if len(exercised) < 2 or (width > 1 and grouped != {"control", "candidate"}):
        passed = False
    return decision(policy, policy["max_session_mib"], 0, shared=shared if passed else None,
                    burst_metrics=metrics)


def qualify_replays(policy, reports):
    """Keep a route only if every measured replay independently qualifies."""
    if not reports:
        raise ValueError("missing burst replay")
    if len(reports) == 1:
        return qualify(policy, reports[0])
    shared = reports[0]["shared_sha256"]
    runs, seen, outputs = [], set(), {}
    for report in reports:
        if report["shared_sha256"] != shared:
            raise ValueError("different shared packages across replays")
        result = qualify(policy, report)
        signature = json.dumps(report["trials"], sort_keys=True, allow_nan=False)
        if signature in seen:
            raise ValueError("duplicate burst replay")
        seen.add(signature)
        for trial in report["trials"]:
            mix = tuple(trial["prompt_lengths"])
            expected = outputs.setdefault(mix, trial["verified_sha256"])
            if expected != trial["verified_sha256"]:
                raise ValueError("different generated IDs across replays")
        runs.append(dict(selected=result["selected"], burst_metrics=result["burst_metrics"]))
    passed = all(run["selected"] == "shared" for run in runs)
    return decision(policy, policy["max_session_mib"], 0, shared=shared if passed else None,
                    replays=runs)


def select(screen, holdout, budget, *, additional=()):
    if type(budget) is not int or budget < 1:
        raise ValueError("invalid session budget")
    if screen.get("batch_size", 1) != 1:
        raise ValueError("use shared routing and mixed bursts for batched plans")
    metrics = measure(screen)
    for panel in (holdout, *additional):
        extra = measure(panel)
        if metrics.keys() & extra.keys():
            raise ValueError("overlapping validation lengths")
        same_deployment(screen, panel)
        metrics.update(extra)
    passed = all(faster(panel) for panel in metrics.values())
    memory = screen["session_mib"]
    best = int(passed and memory[1] <= budget)
    return decision(screen, budget, best, candidate_metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("additional", nargs="*", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--max-device-mib", type=int, help="cap all device reservations for a route")
    parser.add_argument("--route-lengths", action="store_true",
                        help="match repeated lengths measured with disjoint prompt IDs")
    parser.add_argument("--shared-worker", action="store_true",
                        help="route within one worker with shared device weights")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--shared-attention", action="store_true",
                       help="test compatible paged attention launches across per-request plans")
    modes.add_argument("--unanimous", action="store_true",
                        help="keep an opening batch on control unless every length qualifies")
    parser.add_argument("--fallback-control", action="store_true",
                        help="emit a bound control decision if no length passes or the route exceeds budget")
    parser.add_argument("--qualify", type=Path, action="append",
                        help="require each supplied paired mixed-burst replay to pass")
    args = parser.parse_args()
    if args.max_device_mib is not None and not args.route_lengths:
        parser.error("--max-device-mib requires --route-lengths")
    if args.fallback_control and (not args.route_lengths or args.qualify):
        parser.error("--fallback-control requires --route-lengths without --qualify")
    if args.shared_attention and not args.shared_worker:
        parser.error("--shared-attention requires --shared-worker")
    if args.unanimous and not args.shared_worker:
        parser.error("--unanimous requires --shared-worker")
    if args.qualify and not args.shared_worker:
        parser.error("--qualify requires --shared-worker")
    if args.shared_worker and not args.route_lengths:
        parser.error("--shared-worker requires --route-lengths")
    try:
        options = {}
        if args.route_lengths:
            options.update(max_device_mib=args.max_device_mib, shared_worker=args.shared_worker, unanimous=args.unanimous,
                           fallback_control=args.fallback_control, shared_attention=args.shared_attention)
        decide = route if args.route_lengths else select
        policy = decide(json.loads(args.screen.read_bytes()), json.loads(args.holdout.read_bytes()),
                        args.max_session_mib, additional=[json.loads(p.read_bytes()) for p in args.additional], **options)
        if args.qualify:
            policy = qualify_replays(policy, [json.loads(path.read_bytes()) for path in args.qualify])
        print(json.dumps(policy, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
