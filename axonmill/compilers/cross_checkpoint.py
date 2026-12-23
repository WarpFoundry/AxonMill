"""Reject a shared worker change that drops required answers on any checkpoint."""
import argparse
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import re

from .ablation import _panel
from .retention import score, token


def _source_comparison(source, manifest, raw, control, peer, runs):
    """Describe source agreement without relaxing control or peer retention."""
    if source["checkpoint_sha256"] != manifest:
        raise ValueError("source checkpoint mismatch")
    rows = source["samples"]
    reference = dict(quality_sha=source["panel_sha256"], tokenizer=source["tokenizer"],
                     rows=[dict(id=r["id"], answer=r["answer"], token=r["token"],
                                score=r["logprob"]) for r in rows])
    _, base, (original,), measure = _panel(raw, control, peer, reference)
    for row in rows:
        gap, margin = row["gap"], row["margin"]
        for value in (gap, margin):
            if type(value) not in (int, float) or not 0 <= value < float("inf"):
                raise ValueError("invalid source gap")
        higher = token(row["higher"])
        if ((higher == 0) != (gap == 0) or
                (row["token"] == row["answer"] and gap != 0) or
                (row["token"] != row["answer"] and gap < margin)):
            raise ValueError("inconsistent source ranks")

    def compare(run):
        missed = [r for r, p in zip(rows, peer["rows"], strict=True)
                  if p["token"] == r["answer"] != run[r["id"]]]
        return dict(matches=sum(run[k] == original[k] for k in original),
                    lost_source=sum(run[r["id"]] != r["answer"] == r["token"] for r in rows),
                    peer_loss_matches_source=sum(run[r["id"]] == r["token"] for r in missed),
                    peer_loss_source_top_tie=sum(r["gap"] == r["margin"] == 0 for r in missed),
                    peer_loss_source_below_top=sum(r["gap"] > 0 for r in missed))

    return (dict(**measure(original), tied=sum(r["margin"] == 0 for r in rows),
                 control=compare(base)), [compare(run) for run in runs])


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def read_peer(path):
    """Accept native rows or a paired quality trace without dropping reverse scores."""
    trace = json.loads(Path(path).read_bytes())
    if "samples" not in trace:
        return trace
    if "rows" in trace or trace.get("mode") != "quality" or trace.get("greedy_verified") is not True:
        raise ValueError("expected paired greedy quality trace")
    port = trace.get("peer")
    if not isinstance(port, str) or not re.fullmatch("[1-9][0-9]{0,4}", port) or int(port) > 65535:
        raise ValueError("expected independent loopback peer")
    counts = trace.get("clamps_before")
    if not isinstance(counts, list) or len(counts) != 3 or counts != trace.get("clamps_after"):
        raise ValueError("missing or changed sampling counters")
    for value in counts + trace["clamps_after"]:
        token(value)
    rows = []
    for sample in trace["samples"]:
        reverse = sample.get("reverse")
        if not isinstance(reverse, dict):
            raise ValueError("paired quality trace requires reverse scores")
        choice = token(sample["peer"])
        if token(reverse.get("peer")) != choice:
            raise ValueError("unstable peer choice")
        rows.append(dict(id=token(sample["id"]), answer=token(sample["answer"]),
                         token=choice, score=score(sample["peer_logprob"]),
                         reverse=choice, reverse_score=score(reverse.get("peer_logprob"))))
    return dict(quality_sha=digest(trace["panel_sha256"]),
                tokenizer=digest(trace["text_tokenizer_sha256"]), rows=rows)


def reverse_drift(capture):
    rows = capture["rows"]
    if not any("reverse_score" in row or "reverse" in row for row in rows):
        return []
    if not all("reverse_score" in row and "reverse" in row for row in rows):
        raise ValueError("partial reverse capture")
    return [row["id"] for row in rows if score(row["reverse_score"]) != row["score"]]


def _score_bands(panel, peer, control, candidates, drift, boundaries):
    """Compare the same greedy event on a fixed set within each length band."""
    groups = [dict(min_tokens=lo, questions=0, unstable_peer=0,
                   different_choice=0, common=0, control_mae=0.,
                   worker_mae=dict.fromkeys(candidates, 0.))
              for lo in (1, *boundaries)]
    unstable = set(drift)
    for i, question in enumerate(panel["rows"]):
        tokens = question.get("tokens")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError("score bands require nonempty token lists")
        group = groups[bisect_right(boundaries, len(tokens))]
        group["questions"] += 1
        ref = peer["rows"][i]
        if ref["id"] in unstable:
            group["unstable_peer"] += 1
            continue
        base = control["rows"][i]
        rows = {name: run["rows"][i] for name, run in candidates.items()}
        if any(row["token"] != ref["token"] for row in (base, *rows.values())):
            group["different_choice"] += 1
            continue
        group["common"] += 1
        group["control_mae"] += abs(base["score"] - ref["score"])
        for name, row in rows.items():
            group["worker_mae"][name] += abs(row["score"] - ref["score"])
    for group in groups:
        n = group["common"]
        group["control_mae"] = group["control_mae"] / n if n else None
        group["worker_mae"] = {name: total / n if n else None
                               for name, total in group["worker_mae"].items()}
    return groups


def _cuda_target(capture, manifest):
    target = capture.get("target")
    if not isinstance(target, dict) or set(target) != {"cuda", "host_sha256", "context", "sessions"}:
        raise ValueError("expected a CUDA-bound capture")
    digest(target["host_sha256"])
    digest(capture["worker_sha256"])
    gpu = target["cuda"]
    if (not isinstance(gpu, dict) or
            set(gpu) != {"name", "driver", "memory_mib", "compute_capability"} or
            not all(isinstance(gpu[k], str) and gpu[k].strip() for k in ("name", "driver")) or
            not isinstance(gpu["compute_capability"], str) or
            not re.fullmatch(r"[0-9]+\.[0-9]+", gpu["compute_capability"]) or
            type(gpu["memory_mib"]) is not int or gpu["memory_mib"] <= 0 or
            type(target["context"]) is not int or target["context"] != 1024 or
            type(target["sessions"]) is not int or target["sessions"] != 1):
        raise ValueError("invalid CUDA target or deployment limits")
    if capture["checkpoint_sha256"] != manifest:
        raise ValueError("wrong checkpoint for CUDA capture")
    if not all("reverse" in row and "reverse_score" in row for row in capture["rows"]):
        raise ValueError("missing reverse measurements")
    return target


def _shortlist(cases, candidates, sources, history, results):
    """Return whole-worker timing candidates. Never synthesize a per-prompt plan."""
    if sources is None or not all(history.get(key) for key in cases):
        raise ValueError("timing shortlist requires sources and peer history for every checkpoint")
    target = None
    eligible = {}
    for key, (_, manifest, control, peer) in cases.items():
        if peer.get("checkpoint_sha256", manifest) != manifest:
            raise ValueError("peer checkpoint mismatch")
        signatures = {}
        for capture in [control, *(runs[key] for runs in candidates.values())]:
            measured = _cuda_target(capture, manifest)
            signature = [(r["token"], r["score"]) for r in capture["rows"]]
            if signatures.setdefault(capture["worker_sha256"], signature) != signature:
                raise ValueError("same worker produced inconsistent answers or scores")
            if target is not None and measured != target:
                raise ValueError("inconsistent CUDA targets")
            target = measured
        workers = set()
        for result in results.values():
            case = result["cases"][key]
            if not (case["lost_control"] or case["required_losses"] or case["source"]["lost_source"]):
                workers.add(result["worker_sha256"])
        eligible[manifest] = sorted(workers)
    return dict(target=target, eligible_by_checkpoint=eligible,
                covered=all(eligible.values()))


def _verify_imports(candidates, imports):
    """Compare the two installed graph paths to the same direct worker."""
    if imports.keys() != candidates.keys():
        raise ValueError("missing or unexpected worker in graph captures")
    signatures = {}
    for name, runs in candidates.items():
        if runs.keys() != imports[name].keys():
            raise ValueError("incomplete checkpoint coverage in graph captures")
        for key, direct in runs.items():
            pair = imports[name][key]
            build = pair["build"]
            if set(build["exports"]) != {"decoder.pt2", "decoder.onnx"}:
                raise ValueError("expected both export fingerprints")
            for value in build["exports"].values():
                digest(value)
            graphs = build["checkpoints"]
            files = ("config.json", "model.safetensors", "tokenizer.json")
            if (set(graphs) != {"pt2", "onnx"} or graphs["pt2"] != graphs["onnx"]
                    or set(graphs["pt2"]) != set(files)):
                raise ValueError("inconsistent lowered checkpoints")
            hashes = graphs["pt2"]
            manifest = "".join(f"{digest(hashes[f])}  {f}\n" for f in files)
            sha = hashlib.sha256(manifest.encode()).hexdigest()
            if signatures.setdefault(key, sha) != sha or hashes["tokenizer.json"] != direct["tokenizer"]:
                raise ValueError("graph changed between workers or wrong tokenizer")
            expected = dict(direct, checkpoint_sha256=sha)
            for kind in ("pt2", "onnx"):
                if json.dumps(pair[kind], sort_keys=True) != json.dumps(expected, sort_keys=True):
                    raise ValueError(f"{name}/{key}/{kind} differs from the direct capture")
    return signatures


def evaluate(cases, candidates, *, score_boundaries=(), sources=None, history=None, timing_shortlist=False,
             graph_pairs=None):
    """Screen complete workers only. Never choose an execution path per prompt."""
    if len(cases) < 2 or not candidates:
        raise ValueError("need multiple checkpoints and at least one worker")
    if sources is not None and sources.keys() != cases.keys():
        raise ValueError("incomplete source coverage")
    if (any(type(n) is not int or n <= 1 for n in score_boundaries) or
            sorted(set(score_boundaries)) != list(score_boundaries)):
        raise ValueError("score boundaries must increase strictly from above 1")
    results = {}
    for name, runs in candidates.items():
        if runs.keys() != cases.keys():
            raise ValueError("incomplete checkpoint coverage")
        workers = {digest(r.get("worker_sha256")) for r in runs.values()}
        if len(workers) != 1:
            raise ValueError("worker changed across checkpoints")
        results[name] = dict(worker_sha256=workers.pop(), cases={}, retained=True)
    history = history or {}
    if history.keys() - cases.keys():
        raise ValueError("unknown checkpoint in peer history")
    references = {}
    if len({digest(case[1]) for case in cases.values()}) != len(cases):
        raise ValueError("duplicate checkpoint manifest")
    for key, (raw, manifest, control, peer) in cases.items():
        captures = [runs[key] for runs in candidates.values()]
        if any(c.get("checkpoint_sha256") != manifest for c in captures):
            raise ValueError("candidate checkpoint mismatch")
        sha, base, runs, measure = _panel(raw, control, peer, *captures)
        if any(reverse_drift(capture) for capture in [control, *captures]):
            raise ValueError("unstable reverse log probability")
        drift = reverse_drift(peer)
        labels = json.loads(raw)
        required = {row["id"]: labels["letters"][row["answer"]] for row in labels["rows"]}
        prior = history.get(key, ())
        historical = set()
        prior_drift, differences = [], []
        for capture in prior:
            if capture.get("checkpoint_sha256", manifest) != manifest:
                raise ValueError("historical checkpoint mismatch")
            _, _, (predictions,), _ = _panel(raw, control, peer, capture)
            historical.update(i for i, correct in required.items() if predictions[i] == correct)
            prior_drift.append(reverse_drift(capture))
            pairs = list(zip(peer["rows"], capture["rows"], strict=True))
            differences.append(dict(
                choices=sum(a["token"] != b["token"] for a, b in pairs),
                scores_on_same_choice=sum(a["token"] == b["token"] and a["score"] != b["score"]
                                          for a, b in pairs)))
        current = {r["id"] for r in peer["rows"] if r["token"] == required[r["id"]]}
        floor = current | historical
        # This lower bound even permits an impossible oracle to pick a
        # different result on every row. It cannot certify a real worker.
        unreachable = sum(
            all(run[i] != required[i] for run in [base, *runs]) for i in floor
        )
        references[key] = dict(quality_sha=sha, checkpoint_sha256=manifest,
                               questions=len(base), control=measure(base),
                               peer_reverse_scores=sum("reverse_score" in r for r in peer["rows"]),
                               peer_score_drift=drift,
                               unreachable_peer_answers=unreachable)
        if prior_drift:
            references[key]["history"] = dict(required=len(floor), additional=len(floor-current),
                                              score_drift=prior_drift, differences=differences)
        if score_boundaries:
            references[key]["score_bands"] = _score_bands(
                labels, peer, control, {name: runs[key] for name, runs in candidates.items()},
                drift, score_boundaries)
        for result, run in zip(results.values(), runs, strict=True):
            counts = measure(run)
            result["cases"][key] = counts
            if prior_drift:
                counts["required_losses"] = [i for i in required if i in floor and run[i] != required[i]]
            if counts["lost_control"] or counts["lost_peer"] or counts.get("required_losses"):
                result["retained"] = False
        if sources is not None:
            references[key]["source"], comparisons = _source_comparison(
                sources[key], manifest, raw, control, peer, runs)
            for result, comparison in zip(results.values(), comparisons, strict=True):
                result["cases"][key]["source"] = comparison
                if comparison["lost_source"]:
                    result["retained"] = False
    report = dict(checkpoints=references, workers=results)
    if timing_shortlist:
        report["timing_shortlist"] = _shortlist(cases, candidates, sources, history, results)
    if graph_pairs is not None:
        if not timing_shortlist:
            raise ValueError("graph captures require a target-bound timing shortlist")
        report["verified_graph_manifests"] = _verify_imports(candidates, graph_pairs)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--graph-pair", action="append", nargs=3, metavar=("WORKER", "KEY", "CAPTURE"),
                     help="Require both installed graph imports to reproduce each direct run.")
    cli.add_argument("--timing-shortlist", action="store_true",
                     help="List answer-preserving workers for timing on one measured CUDA target.")
    cli.add_argument("--score-boundary", action="append", type=int, default=[],
                     help="Start a new diagnostic band at this prompt length. Repeat in increasing order.")
    cli.add_argument("--case", action="append", nargs=5, required=True,
                     metavar=("KEY", "PANEL", "MANIFEST", "CONTROL", "PEER"))
    cli.add_argument("--run", action="append", nargs=3, required=True,
                     metavar=("WORKER", "KEY", "CAPTURE"))
    cli.add_argument("--source", action="append", nargs=2, metavar=("KEY", "SOURCE"),
                     help="Require original model answer retention on every checkpoint.")
    cli.add_argument("--history", action="append", nargs=2, metavar=("KEY", "EARLIER_PEER"))
    args = cli.parse_args()
    cases, candidates = {}, {}
    for key, panel, manifest, control, peer in args.case:
        if key in cases:
            cli.error("duplicate checkpoint")
        cases[key] = (Path(panel).read_bytes(), hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
                      json.loads(Path(control).read_bytes()),
                      read_peer(peer))
    for name, key, path in args.run:
        runs = candidates.setdefault(name, {})
        if key in runs:
            cli.error("duplicate capture")
        runs[key] = json.loads(Path(path).read_bytes())
    sources = {}
    for key, path in args.source or ():
        if key in sources:
            cli.error("duplicate source")
        sources[key] = json.loads(Path(path).read_bytes())
    history = {}
    for key, path in args.history or ():
        if key not in cases:
            cli.error("unknown checkpoint in peer history")
        history.setdefault(key, []).append(read_peer(path))
    pairs = {}
    for name, key, path in args.graph_pair or ():
        if key in pairs.setdefault(name, {}):
            cli.error("duplicate graph pair")
        pairs[name][key] = json.loads(Path(path).read_bytes())
    result = evaluate(cases, candidates, score_boundaries=args.score_boundary, sources=sources or None,
                      history=history, timing_shortlist=args.timing_shortlist,
                      graph_pairs=pairs or None)
    print(json.dumps(result, indent=2, sort_keys=True))
    if (not any(w["retained"] for w in result["workers"].values()) or
            any(c["peer_score_drift"] or any(c.get("history", {}).get("score_drift", []))
                for c in result["checkpoints"].values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
