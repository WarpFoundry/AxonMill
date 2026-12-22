"""Select a static or incremental BF16 deployment using disjoint screening and confirmation inputs."""
import argparse
from dataclasses import dataclass
import gzip
import hashlib
import zlib
import json
import math
from pathlib import Path
from statistics import median

from .placement import check_placement
from . import burst_metrics, check_panel, external, strategies
from .prefix import graph_digest, stream_profile
from .artifacts import library_files
from .select_batch import digest


DEFAULT_SPEEDUP = 1.03
CHECKS = {"decoder-replay-v3": "first_tokens", "decoder-replay-v4": "check_tokens"}
RANKED = ("decoder-replay-v2", *CHECKS)
DECODERS = ("decoder-replay-v1", *RANKED)


@dataclass(frozen=True, kw_only=True)
class DecoderCandidate(strategies.Candidate):
    first_speedup: float
    decode_speedup: float


def decode_first(candidates):
    """Rank screened plans by their weakest continuation speedup."""
    if not all(isinstance(c, DecoderCandidate) for c in candidates):
        raise ValueError("decode-first requires single-stream decoder measurements")
    return max(candidates, key=lambda c: (c.decode_speedup, c.first_speedup, -c.session_mib)).name


def ranking_option(parser):
    parser.add_argument("--protect-graph", metavar="SHA256", type=digest,
                        help="require parity with this remeasured decoder graph on both imports")
    parser.add_argument("--decode-first", action="store_true",
                        help="rank eligible decoder plans by minimum continuation speedup, then first token")


def positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("invalid count, timing or memory sample")
    return n


def score_outputs(traces, vocabulary, count, generated):
    """Validate every ranked prediction and recover the timed greedy output hashes."""
    if not isinstance(traces, list) or len(traces) != count:
        raise ValueError("missing score cases")
    outputs = []
    for steps in traces:
        if not isinstance(steps, list) or len(steps) != generated:
            raise ValueError("incomplete score trajectory")
        ids = []
        for ranked in steps:
            if not isinstance(ranked, list) or len(ranked) != min(8, vocabulary):
                raise ValueError("incomplete ranked scores")
            seen = set()
            previous = None
            for entry in ranked:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise ValueError("invalid ranked score")
                token, score = entry
                if (type(token) is not int or not 0 <= token < vocabulary or token in seen
                        or type(score) not in (float, int) or not math.isfinite(score)
                        or previous is not None and (-score, token) <= previous):
                    raise ValueError("invalid score or rank order")
                previous = (-score, token)
                seen.add(token)
            ids.append(ranked[0][0])
        outputs.append(graph_digest(ids))
    return outputs


def continuation_field(report):
    generated = report["generated"]
    if type(generated) is not int or generated not in (16, 17):
        raise ValueError("invalid decoder panel")
    return f"next{generated-1}_ns"


def validate_checks(report, ids, artifacts, vocab):
    key = CHECKS.get(report["schema"])
    sequences = key == "check_tokens"
    error = "invalid continuation checks" if sequences else "invalid first-token checks"
    present = set(report).intersection(CHECKS.values())
    if not key:
        if present or "check_cases" in report:
            raise ValueError("unexpected first-token or continuation checks")
        return None
    prompts = report.get("check_cases")
    tokens = report.get(key)
    if (present != {key} or not isinstance(prompts, list) or not prompts
            or not isinstance(tokens, dict) or tokens.keys() != artifacts.keys()):
        raise ValueError(error)
    seen = set(ids)
    counts = []
    for item in prompts:
        if sequences:
            if not isinstance(item, dict) or set(item) != {"prompt", "steps"}:
                raise ValueError(error)
            counts.append(check_panel.step_count(item["steps"]))
            item = item["prompt"]
        else:
            counts.append(1)
        if digest(item) in seen:
            raise ValueError(error)
        seen.add(item)
    if sequences and max(counts) == 1:
        raise ValueError(error)
    for rows in tokens.values():
        if not isinstance(rows, list) or len(rows) != len(prompts):
            raise ValueError(error)
        for row, count in zip(rows, counts, strict=True):
            seq = row if sequences else [row]
            if (not isinstance(seq, list) or len(seq) != count
                    or any(type(t) is not int or not 0 <= t < vocab for t in seq)):
                raise ValueError(error)
    return key


def inspect(report):
    artifacts = report["artifacts"]
    decoder = report["schema"] in DECODERS
    matrix = report["schema"] == "matrix-replay-v1"
    burst = matrix or report["schema"] == "burst-replay-v1"
    phases = ("first_ns", continuation_field(report)) if decoder else ("latency_ns",)
    if (report["schema"] not in ("static-replay-v1", *DECODERS, "burst-replay-v1", "matrix-replay-v1") or positive(report["repeats"]) < 7
            or not isinstance(report["hardware"], str) or not report["hardware"].strip()
            or len(artifacts) < 2 or any(not name.strip() for name in artifacts)):
        raise ValueError("incomplete graph comparison")
    for k in ("host_sha256", "device_sha256"):
        digest(report[k])
    base = artifacts["original"]
    profiles = any("direct_stream" in item for item in artifacts.values())
    fixed_stream = decoder and profiles and all(
        item.get("direct_stream") == base.get("direct_stream") for item in artifacts.values())
    unique = set()
    for name, item in artifacts.items():
        positive(item["session_mib"])
        for k in ("worker_sha256", "weights_sha256", "manifest_sha256"):
            digest(item[k])
        if any(item[k] != base[k] for k in ("worker_sha256", "weights_sha256")):
            raise ValueError("mixed workers or weights")
        if (burst or decoder) and ("library_sha256" in item or "extra_library_sha256" in item):
            raise ValueError("unexpected library in non-native replay")
        if profiles:
            profile = item.get("direct_stream")
            if (burst or not isinstance(profile, dict) or set(profile) != {"turns", "cpu_placement"}
                    or (not fixed_stream and dict(item, direct_stream=None) != dict(base, direct_stream=None))):
                raise ValueError("stream profiles require identical single-session artifacts")
            if decoder:
                digest(item["graph_sha256"])
            else:
                for value in library_files(item).values():
                    digest(value)
            checked = stream_profile(profile["turns"], profile["cpu_placement"])
            key = item["graph_sha256"] if fixed_stream else graph_digest(checked)
        elif burst:
            digest(item["graph_sha256"])
            if matrix:
                digest(item["deployment_sha256"])
                if item["row_range"] != base["row_range"] or item.get("max_iterations") != base.get("max_iterations"):
                    raise ValueError("different matrix row or iteration limits")
            key = burst_metrics.width(item, base)
        elif decoder:
            key = digest(item["graph_sha256"])
        else:
            libraries = tuple(map(digest, library_files(item).values()))
            retained = tuple(library_files(base).values())
            if name != "original" and not libraries:
                raise ValueError("missing replacement library")
            if libraries[:len(retained)] != retained or len(libraries) > len(retained)+1:
                raise ValueError("changed library for retained native calls")
            key = item["manifest_sha256"], libraries
        if key in unique:
            raise ValueError("duplicate artifact")
        unique.add(key)

    cases = report["cases"]
    if set(cases) != {"screen", "holdout"} or min(map(len, cases.values())) < 3:
        raise ValueError("missing input panel")
    if burst:
        burst_metrics.validate(report)
    if decoder:
        lengths = report["prompt_lengths"]
        if (not isinstance(lengths, list) or any(len(group) != len(lengths) for group in cases.values())
                or any(type(n) is not int or n < 1 for n in lengths) or len(set(lengths)) < 2):
            raise ValueError("invalid decoder panel")
    ids = [digest(i) for group in cases.values() for i in group]
    if len(set(ids)) != len(ids):
        raise ValueError("overlapping inputs")
    scored = report["schema"] in RANKED
    if scored:
        vocab = report.get("vocabulary")
        traces = report.get("top_scores")
        if (type(vocab) is not int or not 1 <= vocab <= 262144 or not isinstance(traces, dict)
                or traces.keys() != artifacts.keys()
                or any(not isinstance(v, dict) or v.keys() != cases.keys() for v in traces.values())):
            raise ValueError("missing or invalid decoder score evidence")
    elif "top_scores" in report:
        raise ValueError("unexpected score evidence")
    check_key = validate_checks(report, ids, artifacts, report.get("vocabulary"))
    runs = report["runs"]
    observed = any("runtime" in row for row in runs)
    if fixed_stream and not observed:
        raise ValueError("fixed stream plan comparison requires observed placement")
    launcher = None
    count = len(artifacts)
    order = [r["name"] for r in runs[:count]]
    if len(runs) != 4*count or set(order) != set(artifacts) or order[0] != "original":
        raise ValueError("incomplete trials")
    scores = {}
    for index, panel in enumerate(("screen", "holdout")):
        rows = {k: [] for k in order}
        for offset, sequence in enumerate((order, order[::-1])):
            start = (index*2+offset)*count
            for i, name in enumerate(sequence):
                row = runs[start+i]
                if (row["panel"] != panel or row["name"] != name
                        or len(row["outputs"]) != len(cases[panel])
                        or any(field not in row or len(row[field]) != len(cases[panel]) for field in phases)):
                    raise ValueError("incomplete cases or wrong launch order")
                if observed:
                    state = row.get("runtime")
                    mask = check_placement(state, physical=True)
                    config = stream_profile(state.get("stream_turns", 1), state["cpu_placement"])
                    if (not profiles or config != artifacts[name]["direct_stream"]
                            or launcher is not None and launcher != mask):
                        raise ValueError("stream placement or turns changed")
                    launcher = mask
                for output in row["outputs"]:
                    digest(output)
                if positive(row["warmup_ns"]) < 150_000_000 or positive(row["warmup_rounds"]) < 2:
                    raise ValueError("incomplete resident warmup")
                positive(row["peak_bytes"])
                for values in (series for field in phases for series in row[field]):
                    if len(values) != report["repeats"]:
                        raise ValueError("incomplete timing series")
                    for value in values:
                        positive(value)
                rows[name].append(row)
        original = rows["original"]
        if original[0]["outputs"] != original[1]["outputs"]:
            raise ValueError("unstable control")
        scores[panel] = {}
        for name, trials in rows.items():
            failures = set()
            if check_key and report[check_key][name] != report[check_key]["original"]:
                failures.add(check_key)
            if scored:
                actual = traces[name][panel]
                expected = traces["original"][panel]
                outputs = score_outputs(actual, vocab, len(cases[panel]), report["generated"])
                if any(row["outputs"] != outputs for row in trials):
                    raise ValueError("ranked scores disagree with timed outputs")
                if any(a[0] != b[0] for a, b in zip(actual, expected, strict=True)):
                    failures.add("prefill_scores")
                if any(a[1:] != b[1:] for a, b in zip(actual, expected, strict=True)):
                    failures.add("decode_scores")
            tails = []
            ratios = {field: [] for field in phases}
            for control, trial in zip(original, trials, strict=True):
                if burst:
                    baseline, _ = burst_metrics.statistics(control, report["profiles"], 1)
                    measured, full = burst_metrics.statistics(trial, report["profiles"], artifacts[name]["width"])
                    if not full:
                        failures.add("unobserved_width")
                    tails.extend(a/b for a, b in zip(baseline, measured, strict=True))
                if trial["outputs"] != control["outputs"]:
                    failures.add("output")
                if trial["peak_bytes"] > control["peak_bytes"]:
                    failures.add("peak")
                for field in phases:
                    ratios[field].extend(median(a)/median(b) for a, b in
                                         zip(control[field], trial[field], strict=True))
            if not burst and artifacts[name]["session_mib"] > base["session_mib"]:
                failures.add("reservation")
            floors = [min(ratios[field]) for field in phases]
            if min(floors) < 1:
                failures.add("latency")
            if burst and min(tails) < 1:
                failures.add("p95")
            score = dict(speedup=min(floors), failures=sorted(failures))
            if burst:
                score.update(p95_speedup=min(tails), width=artifacts[name]["width"])
            if decoder:
                score.update(first_speedup=floors[0], decode_speedup=floors[1])
            scores[panel][name] = score
    return scores


def speedup_argument(parser):
    parser.add_argument("--min-speedup", type=float, default=DEFAULT_SPEEDUP,
                        help="offline replacement threshold, 1 for parity (default %(default)s)")


def check_speedup(value):
    if type(value) not in (int, float) or not 1 <= value < math.inf:
        raise ValueError("minimum speedup must be finite and at least 1")


def guard_decoder(reports, scores, graph):
    """Keep the existing seed checks and compare each challenger with the incumbent."""
    artifacts = reports[0]["artifacts"]
    if len(reports) < 2 or reports[0]["schema"] not in RANKED:
        raise ValueError("protected graph requires repeated ranked decoder reports")
    matches = [k for k, item in artifacts.items() if item["graph_sha256"] == digest(graph)]
    if len(matches) != 1:
        raise ValueError("expected one measured protected graph")
    incumbent, = matches
    for panel, results in scores.items():
        if results[incumbent]["failures"]:
            raise ValueError("protected graph failed seed checks")
        for report in reports:
            # inspect() verified order, case alignment, samples and artifacts.
            runs = {name: [] for name in artifacts}
            for row in report["runs"]:
                if row["panel"] == panel:
                    runs[row["name"]].append(row)
            reference = runs[incumbent]
            for name, result in results.items():
                failures = set(result["failures"])
                if artifacts[name]["session_mib"] > artifacts[incumbent]["session_mib"]:
                    failures.add("protected_reservation")
                for base, trial in zip(reference, runs[name], strict=True):
                    if trial["peak_bytes"] > base["peak_bytes"]:
                        failures.add("protected_peak")
                    for field, phase in (("first_ns", "first"), (continuation_field(report), "decode")):
                        for length, before, after in zip(report["prompt_lengths"], base[field],
                                                         trial[field], strict=True):
                            if median(after) > median(before):
                                failures.add(f"protected_{phase}@{length}")
                result["failures"] = sorted(failures)
    return incumbent


def select(report, budget, selector=strategies.speed, *, repeats=(), min_speedup=DEFAULT_SPEEDUP,
           protect_graph=None):
    check_speedup(min_speedup)
    positive(budget)
    scores = inspect(report)
    decoder = report["schema"] in DECODERS
    matrix = report["schema"] == "matrix-replay-v1"
    burst = matrix or report["schema"] == "burst-replay-v1"
    artifacts = report["artifacts"]
    seen = {graph_digest(report["runs"])}
    repeats = tuple(repeats)
    for other in repeats:
        current = inspect(other)
        fields = ("schema", "hardware", "device_sha256", "host_sha256", "cases", "artifacts", "repeats")
        if burst:
            fields += ("profiles", "scheduler")
        if decoder:
            fields += ("prompt_lengths", "generated")
        if (any(report[k] != other[k] for k in fields)
                or report["runs"][0].get("runtime", {}).get("launcher")
                != other["runs"][0].get("runtime", {}).get("launcher")):
            raise ValueError("incomparable replay")
        check_key = CHECKS.get(report["schema"])
        if check_key and (
                report["check_cases"] != other["check_cases"]
                or report[check_key]["original"] != other[check_key]["original"]):
            raise ValueError("different first-token control" if check_key == "first_tokens" else "different continuation control")
        if report["schema"] in RANKED and (
                report["vocabulary"] != other["vocabulary"]
                or report["top_scores"]["original"] != other["top_scores"]["original"]):
            raise ValueError("different control scores")
        identity = graph_digest(other["runs"])
        if identity in seen:
            raise ValueError("duplicate replay")
        seen.add(identity)
        for left, right in zip(report["runs"], other["runs"], strict=True):
            if (left["name"] != right["name"] or
                    left["name"] == "original" and left["outputs"] != right["outputs"]):
                raise ValueError("different launch order or control outputs")
        for panel, rows in scores.items():
            for name, score in rows.items():
                new = current[panel][name]
                for field in score.keys() - {"failures"}:
                    score[field] = min(score[field], new[field])
                score["failures"] = sorted(set(score["failures"] + new["failures"]))
    # Apply replacement policy once, after combining all independent replays.
    for rows in scores.values():
        for name, score in rows.items():
            gain = max(score["first_speedup"], score["decode_speedup"]) if decoder else score["speedup"]
            if name != "original" and gain < min_speedup:
                score["failures"] = sorted(set(score["failures"]) | {"latency"})
    if decoder:
        # Rank after applying independent phase floors. Never let one phase
        # compensate for a regression or alternate the winning phase across panels.
        for name, first in scores["screen"].items():
            second = scores["holdout"][name]
            for row in (first, second):
                row["speedup"] = (row["first_speedup"] * row["decode_speedup"]) ** .5
            if (name != "original" and not first["failures"] and not second["failures"]
                    and max(min(first[k], second[k]) for k in ("first_speedup", "decode_speedup")) < min_speedup):
                second["failures"].append("inconsistent_phase")
    fallback = "original"
    if protect_graph is not None:
        fallback = guard_decoder((report, *repeats), scores, protect_graph)
    candidate = DecoderCandidate if decoder else strategies.Candidate
    if burst:
        candidate = burst_metrics.BurstCandidate
    eligible = [candidate(name, artifacts[name]["session_mib"], **{k: v for k, v in row.items() if k != "failures"})
                for name, row in scores["screen"].items() if not row["failures"]]
    chosen = strategies.choose(eligible, selector, budget)
    winner = chosen if not scores["holdout"][chosen]["failures"] else fallback
    if artifacts[winner]["session_mib"] > budget:
        raise ValueError("no confirmed deployment within budget")
    policy = dict(schema="graph-decoder-v1" if decoder else "graph-static-v1", selected=winner, screened=chosen,
                artifact=artifacts[winner], max_session_mib=budget, scores=scores,
                **{k: report[k] for k in ("hardware", "host_sha256", "device_sha256")})
    if protect_graph is not None:
        policy["protected_graph_sha256"] = protect_graph
    if selector is decode_first:
        policy["ranking"] = "decode-first"
    if report["schema"] in RANKED:
        policy["require_top_scores"] = True
    if min_speedup != DEFAULT_SPEEDUP:
        policy["min_speedup"] = float(min_speedup)
    if report["schema"] in CHECKS:
        policy["check_cases_sha256"] = graph_digest(report["check_cases"])
    if burst:
        policy.update(schema="graph-matrix-v1" if matrix else "graph-burst-v1", scheduler=report["scheduler"])
    return policy


def score_argument(parser):
    parser.add_argument("--require-top-scores", action="store_true",
                        help="require matching top eight scores for every single-stream decoder prediction")


def arguments(parser):
    ranking_option(parser)
    score_argument(parser)
    speedup_argument(parser)
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--select-with", type=Path)
    parser.add_argument("--repeat", action="append", default=[], type=Path)
    parser.add_argument("--check-prompts", type=Path, help="require the exact untimed prediction panel")
    parser.add_argument("--verify-policy", type=Path,
                        help="require an exact match to a previously published policy")


def read_report(path):
    data = path.read_bytes()
    if data.startswith(b"\x1f\x8b"):
        try:
            return gzip.decompress(data)
        except (EOFError, OSError, zlib.error) as exc:
            raise ValueError(f"invalid compressed report: {path}") from exc
    return data


def replay_policy(data, repeated, budget, *, selector=strategies.speed, min_speedup=DEFAULT_SPEEDUP,
                  require_top_scores=False, protect_graph=None):
    """Recompute a selection from the original uncompressed measurement bytes."""
    report = json.loads(data)
    if require_top_scores and report.get("schema") not in RANKED:
        raise ValueError("expected decoder score evidence")
    policy = select(report, budget, selector, repeats=map(json.loads, repeated), min_speedup=min_speedup,
                    protect_graph=protect_graph)
    policy["report_sha256"] = hashlib.sha256(data).hexdigest()
    if repeated:
        policy["repeat_sha256"] = [hashlib.sha256(row).hexdigest() for row in repeated]
    return policy


def replay(args):
    if args.decode_first and args.select_with:
        raise ValueError("choose one decoder selector")
    selector = decode_first if args.decode_first else strategies.speed
    policy = replay_policy(read_report(args.report), [read_report(p) for p in args.repeat],
                           args.max_session_mib, min_speedup=args.min_speedup,
                           require_top_scores=args.require_top_scores, protect_graph=args.protect_graph,
                           selector=external.selector(args.select_with) if args.select_with else selector)
    if args.check_prompts:
        prompts = json.loads(args.check_prompts.read_bytes())
        if (not isinstance(prompts, list) or not prompts
                or policy.get("check_cases_sha256") != graph_digest(check_panel.identities(prompts, graph_digest))):
            raise ValueError("different first-token check prompts or continuation lengths")
    payload = json.dumps(policy, indent=2, allow_nan=False) + "\n"
    if args.verify_policy and args.verify_policy.read_bytes() != payload.encode():
        raise ValueError("replayed policy differs from supplied policy")
    print(payload, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    replay(parser.parse_args())
