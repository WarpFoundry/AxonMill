"""Shortlist whole checkpoint policies for a full replay on the target device."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from .retention import token
from .sequential import differences
from .tail_policy import PREFILL_TAILS

_LENGTHS = (16, 128, 512)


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


def shortlist(questions, timing, peer, history, policies):
    """Evaluate all captures of each policy, without routing individual requests."""
    labels, panel = json.loads(questions), json.loads(timing)
    if (len(labels["rows"]) != 384 or len(panel["samples"]) != 30 or
            panel["options"]["max_tokens"] != 16 or not history):
        raise ValueError("expected the full sequential panel and peer history")
    for i, prompt in enumerate(panel["samples"]):
        if prompt["warmup"] is not (i < 6) or len(prompt["prompt"]) != _LENGTHS[i % 3]:
            raise ValueError("unexpected timing workload")
    if not policies.get("scalar") or set(policies) - set(PREFILL_TAILS) or not all(policies.values()):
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
            # A numerical policy can change scores relative to the control.
            # It must retain correct answers and reproduce its own scores.
            diff = differences(questions, timing, control, peer, run, history=history)
            measured = _medians(run)
            metrics.append(dict(correct=sum(r["answer"] == r["token"] for r in run["rows"]),
                                lost_control=diff["lost_control"], lost_peer=diff["required_losses"],
                                drift=diff["score_drift"], median_ns=measured,
                                slower=[k for k in target if measured[k] > target[k]]))
        repeatable = all(_outputs(r) == _outputs(runs[0]) for r in runs[1:])
        failed = not repeatable or any(m["lost_control"] or m["lost_peer"] or m["drift"] or m["slower"]
                                       for m in metrics)
        results[mode] = dict(captures=metrics, matching_outputs=repeatable,
                             status="rejected" if failed else "needs_full_replay")
    eligible = [k for k, v in results.items() if v["status"] == "needs_full_replay"]
    # A common miss survives even the most optimistic choice among the
    # observed runs. Never use the individual labels to dispatch requests.
    shared = set.intersection(*(set(m["lost_peer"]) for policy in results.values()
                                for m in policy["captures"]))
    return dict(quality_sha=hashlib.sha256(questions).hexdigest(), timing_sha=hashlib.sha256(timing).hexdigest(),
                prior_captures=len(history), peer_median_ns=target, policies=results,
                shared_peer_losses=sorted(shared), replay=sorted(eligible))


def _read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def main(argv=None, *, prog=None):
    cli = argparse.ArgumentParser(prog=prog, description=__doc__)
    cli.add_argument("questions", type=Path)
    cli.add_argument("timing", type=Path)
    cli.add_argument("--peer", required=True)
    cli.add_argument("--history", action="append", required=True)
    cli.add_argument("--policy", action="append", nargs=2, required=True, metavar=("MODE", "CAPTURE"))
    args = cli.parse_args(argv)
    try:
        policies = {}
        for mode, path in args.policy:
            policies.setdefault(mode, []).append(_read(path))
        result = shortlist(args.questions.read_bytes(), args.timing.read_bytes(), _read(args.peer),
                           [_read(p) for p in args.history], policies)
    except (OSError, ValueError, TypeError, KeyError, EOFError, OverflowError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(not result["replay"])
