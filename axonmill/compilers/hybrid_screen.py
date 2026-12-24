"""Shortlist whole checkpoint policies for a full replay on the target device."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from .retention import token
from .sequential import _capture, _trace, differences
from .source_panel import check_disjoint
from .tail_policy import PREFILL_TAILS

_LENGTHS = (16, 128, 512)
_POLICIES = set(PREFILL_TAILS) | {"graph:" + name for name in PREFILL_TAILS}


def _medians(capture):
    result = {}
    for key in ("first", "repeat"):
        buckets = {length: [] for length in _LENGTHS}
        for i, sample in enumerate(capture[key]):
            times = [token(t) for t in sample["arrival_ns"]]
            if len(times) != 16 or not times[0] or times != sorted(times) or times[-1] == times[0]:
                raise ValueError("invalid streamed arrival times")
            if i >= 6:
                buckets[_LENGTHS[i % 3]].append((times[0], times[-1] - times[0]))
        for length, pairs in buckets.items():
            if len(pairs) != 8:
                raise ValueError("expected eight timed requests per length")
            for stage, values in zip(("first_token", "decode15"), zip(*pairs), strict=True):
                result[f"{key}/{length}/{stage}"] = median(values)
    return result


def _outputs(report):
    return (report["rows"], [(x["ids"], x["token_logprobs"])
                             for group in ("first", "repeat") for x in report[group]])


def _panel(questions, timing, history):
    labels, panel = json.loads(questions), json.loads(timing)
    if (len(labels["rows"]) != 384 or len(panel["samples"]) != 30 or
            panel["options"]["max_tokens"] != 16 or not history):
        raise ValueError("expected the full sequential panel and peer history")
    for i, prompt in enumerate(panel["samples"]):
        if prompt["warmup"] is not (i < 6) or len(prompt["prompt"]) != _LENGTHS[i % 3]:
            raise ValueError("unexpected timing workload")


def _metric(questions, timing, control, peer, run, history, target, *, report_peer_drift=False):
    diff = differences(questions, timing, control, peer, run, history=history,
                       report_peer_drift=report_peer_drift)
    measured = _medians(run)
    return dict(correct=sum(r["answer"] == r["token"] for r in run["rows"]),
                lost_control=diff["lost_control"], lost_peer=diff["required_losses"],
                drift=diff["score_drift"], median_ns=measured,
                slower=[k for k in target if measured[k] > target[k]])


def _retention(metric, run, original):
    if original is not None:
        correct = {r["id"] for r in run["rows"] if r["token"] == r["answer"]}
        metric["lost_source"] = sorted(original - correct)
        metric["lost_any"] = sorted(set(metric["lost_control"] + metric["lost_peer"] + metric["lost_source"]))
    return metric


def shortlist(questions, timing, peer, history, policies, *, development_source=None):
    """Evaluate all captures of each policy, without routing individual requests."""
    _panel(questions, timing, history)
    original = None
    if development_source is not None:
        _digests({"checkpoint": development_source["checkpoint_sha256"]}, ("checkpoint",))
        original = _source_correct(questions, development_source)[1]
    if not policies.get("scalar") or set(policies) - _POLICIES or not all(policies.values()):
        raise ValueError("expected a scalar control and known policies with captures")
    control = policies["scalar"][0]
    if any(_outputs(r) != _outputs(control) for r in policies["scalar"][1:]):
        raise ValueError("different scalar controls")
    for archive in history:
        _medians(archive)
    target = _medians(peer)
    results = {}
    for mode, runs in policies.items():
        metrics = []
        for run in runs:
            metric = _metric(questions, timing, control, peer, run, history, target)
            metrics.append(_retention(metric, run, original))
        repeatable = all(_outputs(r) == _outputs(runs[0]) for r in runs[1:])
        failed = not repeatable or any(m["lost_control"] or m["lost_peer"] or m.get("lost_source")
                                       or m["drift"] or m["slower"]
                                       for m in metrics)
        results[mode] = dict(captures=metrics, matching_outputs=repeatable,
                             status="rejected" if failed else "needs_full_replay")
    eligible = [k for k, v in results.items() if v["status"] == "needs_full_replay"]
    # A common miss survives even the most optimistic choice among the
    # observed runs. Never use the individual labels to dispatch requests.
    shared = set.intersection(*(set(m["lost_peer"]) for policy in results.values()
                                for m in policy["captures"]))
    report = dict(quality_sha=hashlib.sha256(questions).hexdigest(), timing_sha=hashlib.sha256(timing).hexdigest(),
                  prior_captures=len(history), peer_median_ns=target, policies=results,
                  shared_peer_losses=sorted(shared), replay=sorted(eligible))
    if original is not None:
        report.update(checkpoint_sha256=development_source["checkpoint_sha256"], source_correct=len(original))
        report["shared_source_losses"] = sorted(set.intersection(*(
            set(m["lost_source"]) for policy in results.values() for m in policy["captures"])))
    return report


def _read(path, expected=None):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("capture hash does not match the recorded frontend")
    return json.loads(data)


def _digests(record, names):
    if not isinstance(record, dict) or set(record) != set(names) or any(
            not isinstance(s, str) or len(s) != 64 or any(c not in "0123456789abcdef" for c in s)
            for s in record.values()):
        raise ValueError("invalid paired build hashes")


def _pair_files(build, mode, rounding):
    _digests(build["exports"], ("decoder.pt2", "decoder.onnx"))
    checkpoints = build["checkpoints"]
    if (not isinstance(checkpoints, dict) or set(checkpoints) != {"pt2", "onnx"}
            or checkpoints["pt2"] != checkpoints["onnx"]):
        raise ValueError("different lowered checkpoints")
    files = checkpoints["pt2"]
    _digests(files, ("config.json", "model.safetensors", "tokenizer.json"))
    if "execution" in build and build["execution"] != {"prefill_tail": mode, "rounding": rounding}:
        raise ValueError("schedule differs from build declaration")
    return files


def _recording(path, digest):
    compressed = path.with_suffix(".json.gz")
    if path.exists() and compressed.exists():
        raise ValueError("ambiguous recording")
    return _read(compressed if compressed.exists() else path, digest)


def _alternating_inputs(root):
    build = _read(root / "build.json")
    mode, rounding = (build["execution"][key] for key in ("prefill_tail", "rounding"))
    if mode not in PREFILL_TAILS or rounding not in ("native", "graph"):
        raise ValueError("unknown schedule or rounding")
    files = _pair_files(build, mode, rounding)
    if _read(root / "weights.json")["graph_sha256"] != files["model.safetensors"]:
        raise ValueError("different audited weights")
    kinds = ("pt2", "onnx")
    peer_sha = _read(root / "comparison.json")["reference_sha256"]
    _digests(peer_sha, kinds)
    _digests(build["captures"], kinds)
    runs = [_recording(root / f"{k}.json", build["captures"][k]) for k in kinds]
    peers = [_recording(root / k / "peer.json", peer_sha[k]) for k in kinds]
    identities = [(root / k / "peer.identity").read_bytes() for k in kinds]
    if not identities[0] or identities[0] != identities[1]:
        raise ValueError("reference process settings differ")
    if any(r["tokenizer"] != files["tokenizer.json"] for r in runs):
        raise ValueError("different paired tokenizer")
    if len({_arrivals(r) for r in runs + peers}) != 4:
        raise ValueError("reused timing capture")
    name = ("graph:" if rounding == "graph" else "") + mode
    return name, files, identities[0], runs, peers


def _alternating_report(questions, timing, control, history, name, runs, peers, source):
    original = _source_correct(questions, source)[1] if source is not None else None
    for archive in history:
        _medians(archive)
    captures = []
    for i, kind in enumerate(("pt2", "onnx")):
        # Keep both reference positives, but use only the adjacent run for latency.
        target = _medians(peers[i])
        metric = _metric(questions, timing, control, peers[i], runs[i],
                         [*history, peers[1-i]], target, report_peer_drift=True)
        if f"history-{len(history)}" in metric["drift"]:
            metric["drift"]["other_reference"] = metric["drift"].pop(f"history-{len(history)}")
        _retention(metric, runs[i], original)
        captures.append(dict(frontend=kind, peer_median_ns=target, **metric))
    local_match = _outputs(runs[0]) == _outputs(runs[1])
    peer_match = _outputs(peers[0]) == _outputs(peers[1])
    failed = not local_match or not peer_match or any(
        m["lost_control"] or m["lost_peer"] or m.get("lost_source") or m["drift"] or m["slower"]
        for m in captures)
    result = dict(quality_sha=runs[0]["quality_sha"], timing_sha=runs[0]["timing_sha"],
                  prior_captures=len(history), policy=name, matching_outputs=local_match,
                  matching_references=peer_match, captures=captures, replay=[] if failed else [name])
    if original is not None:
        result["source_correct"] = len(original)
    return result


def alternating(questions, timing, control, history, root, *, holdout=None, development_source=None,
                holdout_history=()):
    """Compare adjacent processes and optionally check the same pair on disjoint inputs."""
    if holdout_history and holdout is None:
        raise ValueError("holdout history requires a holdout panel")
    _panel(questions, timing, history)
    name, files, identity, runs, peers = _alternating_inputs(root)
    result = _alternating_report(questions, timing, control, history, name, runs, peers, development_source)
    if holdout is None:
        return result
    held, source, direct, directory = holdout
    if development_source is None:
        raise ValueError("two-panel comparison requires the development source")
    manifest = development_source.get("checkpoint_sha256")
    _digests({"checkpoint": manifest}, ("checkpoint",))
    if source.get("checkpoint_sha256") != manifest:
        raise ValueError("different source checkpoint manifests")
    result["checkpoint_sha256"] = manifest
    previous = check_disjoint(held, [questions])
    policy, other_files, other_identity, tests, references = _alternating_inputs(directory)
    if (name, files, identity) != (policy, other_files, other_identity):
        raise ValueError("holdout changed policy, checkpoint or reference settings")
    records = [*runs, *peers, *tests, *references, direct, control, *history, *holdout_history]
    if len({_arrivals(r) for r in records}) != len(records):
        raise ValueError("reused timing across panels")
    report = _alternating_report(held, timing, direct, holdout_history, name, tests, references, source)
    report["controls"] = _holdout_controls(held, source, direct, tests, timing, previous)
    if report["controls"]["rejected"] or not report["replay"]:
        report["replay"] = []
        result["replay"] = []
    result["holdout"] = report
    return result


def _arrivals(run):
    return json.dumps([r["arrival_ns"] for key in ("first", "repeat") for r in run[key]])


def paired_shortlist(questions, timing, peer, history, control, pairs, *, development_source=None):
    """Keep named frontends and rounding choices separate from the native control."""
    policies = {"scalar": [control]}
    metadata = {}
    weights = None
    seen = set()
    for mode, rounding, build, pt2, onnx in pairs:
        if mode not in PREFILL_TAILS or rounding not in ("native", "graph"):
            raise ValueError("unknown schedule or rounding")
        name = ("graph:" if rounding == "graph" else "") + mode
        if name in metadata:
            raise ValueError("duplicate checkpoint pair")
        files = _pair_files(build, mode, rounding)
        if weights is None:
            weights = files["model.safetensors"]
        if weights != files["model.safetensors"]:
            raise ValueError("different paired weights")
        for run in (pt2, onnx):
            if run["tokenizer"] != files["tokenizer.json"]:
                raise ValueError("different paired tokenizer")
            # Exact reuse of all arrival timestamps is not a second measurement.
            arrivals = _arrivals(run)
            if arrivals in seen:
                raise ValueError("reused timing capture")
            seen.add(arrivals)
        policies.setdefault(name, []).extend((pt2, onnx))
        metadata[name] = dict(files=files, exports=build["exports"], declared="execution" in build,
                              captures=build.get("captures"))
    if not metadata:
        raise ValueError("expected at least one checkpoint pair")
    result = shortlist(questions, timing, peer, history, policies, development_source=development_source)
    for name, entry in result["policies"].items():
        if name not in metadata:
            entry["status"] = "control_only"
            continue
        entry["build"] = metadata[name]
        for kind, capture in zip(("pt2", "onnx"), entry["captures"][-2:], strict=True):
            capture["frontend"] = kind
    result["replay"] = [name for name in result["replay"] if name in metadata]
    return result


def check_holdout(result, questions, timing, held, source, control, build, runs):
    """Reject a selected pair on independent evidence. Never promote a failed screen."""
    previous = check_disjoint(held, [questions])
    labels = json.loads(held)
    if "checkpoint_sha256" in result and source.get("checkpoint_sha256") != result["checkpoint_sha256"]:
        raise ValueError("different source checkpoint manifests")
    timing_digest = hashlib.sha256(timing).hexdigest()
    if result["quality_sha"] != previous[0] or result["timing_sha"] != timing_digest:
        raise ValueError("screen used a different selection panel")
    selected = [(k, v) for k, v in result["policies"].items() if "build" in v]
    if len(selected) != 1 or len(runs) != 2:
        raise ValueError("holdout requires exactly one selected pair")
    name, entry = selected[0]
    mode, rounding = (build["execution"][k] for k in ("prefill_tail", "rounding"))
    files = _pair_files(build, mode, rounding)
    if (not entry["build"]["declared"] or files != entry["build"]["files"] or
            name != ("graph:" if rounding == "graph" else "") + mode or
            files["tokenizer.json"] != labels["tokenizer"]):
        raise ValueError("holdout changed the selected checkpoint")
    entry["holdout"] = _holdout_controls(held, source, control, runs, timing, previous)
    if entry["holdout"]["rejected"]:
        entry["status"] = "rejected"
        result["replay"] = []
    return result


def _source_correct(held, source):
    labels = json.loads(held)
    digest = hashlib.sha256(held).hexdigest()
    if len(labels["rows"]) != 384 or source["panel_sha256"] != digest or (
            source["tokenizer"] != labels["tokenizer"]):
        raise ValueError("different or incomplete source panel")
    gold = {token(q["id"]): token(labels["letters"][q["answer"]]) for q in labels["rows"]}
    original = set()
    if len(gold) != 384:
        raise ValueError("duplicate source question")
    for row, (key, answer) in zip(source["samples"], gold.items(), strict=True):
        if token(row["id"]) != key or token(row["answer"]) != answer:
            raise ValueError("different source order or labels")
        if token(row["token"]) == answer:
            original.add(key)
    return gold, original


def _holdout_controls(held, source, control, runs, timing, previous):
    gold, original = _source_correct(held, source)
    digest = hashlib.sha256(held).hexdigest()
    timing_digest = hashlib.sha256(timing).hexdigest()
    captures = {}
    seen = set()
    for kind, report in zip(("direct", "pt2", "onnx"), [control, *runs], strict=True):
        rows = _capture(report, digest, timing_digest, gold)
        _medians(report)
        trace = _trace(report, 30, 16)
        arrivals = _arrivals(report)
        if report["tokenizer"] != source["tokenizer"] or arrivals in seen:
            raise ValueError("different tokenizer or reused holdout timing")
        seen.add(arrivals)
        correct = {i for i, (choice, _, _) in rows.items() if choice == gold[i]}
        if kind == "direct":
            direct = correct
        captures[kind] = dict(correct=len(correct), lost_source=sorted(original - correct),
                              lost_direct=sorted(direct - correct),
                              score_drift=[i for i, (_, x, y) in rows.items() if x != y],
                              timing_drift=trace[:len(trace)//2] != trace[len(trace)//2:])
    match = _outputs(runs[0]) == _outputs(runs[1])
    failed = (not match or any(c["score_drift"] or c["timing_drift"] for c in captures.values())
              or any(captures[k]["lost_source"] or captures[k]["lost_direct"] for k in ("pt2", "onnx")))
    return dict(quality_sha=digest, disjoint_from_sha256=previous,
                matching_outputs=match, captures=captures, rejected=failed)


def main(argv=None, *, prog=None):
    cli = argparse.ArgumentParser(prog=prog, description=__doc__)
    cli.add_argument("questions", type=Path)
    cli.add_argument("timing", type=Path)
    reference = cli.add_mutually_exclusive_group(required=True)
    reference.add_argument("--peer")
    reference.add_argument("--alternating", type=Path, metavar="DIRECTORY")
    cli.add_argument("--history", action="append", required=True)
    cli.add_argument("--holdout-history", action="append", type=Path, default=[],
                     help="prior holdout reference for answer retention (repeatable)")
    cli.add_argument("--policy", action="append", nargs=2, required=True, metavar=("MODE", "CAPTURE"))
    cli.add_argument("--pair", action="append", nargs=5, metavar=("MODE", "ROUNDING", "BUILD", "PT2", "ONNX"))
    cli.add_argument("--development-source", type=Path, help="retain original BF16 answers during selection")
    cli.add_argument("--alternating-holdout", nargs=4, type=Path,
                     metavar=("QUESTIONS", "SOURCE", "DIRECT", "DIRECTORY"))
    cli.add_argument("--holdout", nargs=6, type=Path,
                     metavar=("QUESTIONS", "SOURCE", "DIRECT", "BUILD", "PT2", "ONNX"),
                     help="check one fixed --pair against independent source and direct answers")
    args = cli.parse_args(argv)
    if args.holdout_history and not args.alternating_holdout:
        cli.error("--holdout-history requires --alternating-holdout")
    if args.alternating_holdout and not args.alternating:
        cli.error("--alternating-holdout requires --alternating")
    if args.alternating_holdout and not args.development_source:
        cli.error("--alternating-holdout requires --development-source")
    if args.holdout and len(args.pair or []) != 1:
        cli.error("--holdout requires exactly one --pair")
    try:
        policies = {}
        for mode, path in args.policy:
            policies.setdefault(mode, []).append(_read(path))
        questions, timing = args.questions.read_bytes(), args.timing.read_bytes()
        history = [_read(p) for p in args.history]
        original = _read(args.development_source) if args.development_source else None
        if args.development_source and not isinstance(original, dict):
            raise ValueError("invalid development source")
        if args.pair or args.alternating:
            if set(policies) != {"scalar"} or len(policies["scalar"]) != 1:
                raise ValueError("paired screening requires one --policy scalar control")
        if args.alternating:
            if args.pair:
                raise ValueError("alternating directory already contains both imports")
            holdout = None
            if args.alternating_holdout:
                held, source, direct, directory = args.alternating_holdout
                holdout = (held.read_bytes(), _read(source), _read(direct), directory)
            result = alternating(questions, timing, policies["scalar"][0], history, args.alternating,
                                 holdout=holdout, development_source=original,
                                 holdout_history=[_read(p) for p in args.holdout_history])
        elif args.pair:
            pairs = []
            for mode, rounding, path, pt2, onnx in args.pair:
                build = _read(path)
                if not isinstance(build, dict):
                    raise ValueError("invalid paired build")
                if "captures" in build:
                    _digests(build["captures"], ("pt2", "onnx"))
                hashes = build.get("captures", {})
                pairs.append((mode, rounding, build, _read(pt2, hashes.get("pt2")),
                              _read(onnx, hashes.get("onnx"))))
            result = paired_shortlist(questions, timing, _read(args.peer), history, policies["scalar"][0], pairs,
                                      development_source=original)
            if args.holdout:
                held, source, direct, path, pt2, onnx = args.holdout
                build = _read(path)
                _digests(build["captures"], ("pt2", "onnx"))
                runs = [_read(pt2, build["captures"]["pt2"]), _read(onnx, build["captures"]["onnx"])]
                check_holdout(result, questions, timing, held.read_bytes(), _read(source),
                              _read(direct), build, runs)
        else:
            result = shortlist(questions, timing, _read(args.peer), history, policies, development_source=original)
    except (OSError, ValueError, TypeError, KeyError, EOFError, OverflowError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(not result["replay"])
