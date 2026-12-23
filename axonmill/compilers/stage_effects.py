"""Measure how extending one graph change through successive stages affects greedy output."""
import argparse
import gzip
import json
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from .ablation import _panel
from .cross_checkpoint import digest
from .rank_alignment import gaps
from .retention import score, token


class _TieConstraints:
    """Prove conflicts without deriving a decoding policy from answer labels."""

    def __init__(self):
        self.order = TopologicalSorter()
        self.witnesses = {}
        self.truncated = 0

    def require(self, key, answer, rank):
        top = rank[0][1]
        if rank[-1][1] == top:
            self.truncated += 1
        if dict(rank).get(answer, rank[-1][1]) != top:
            return  # The required token is strictly lower. Counted separately.
        for other, value in rank:
            if other != answer and value == top:
                self.order.add(other, answer)
                self.witnesses.setdefault((answer, other), key)

    def conflict(self):
        try:
            self.order.prepare()
        except CycleError as exc:
            cycle = exc.args[1]
            return [self.witnesses[a, b] for a, b in zip(cycle, cycle[1:])]
        return []




def evaluate(raw, control, peer, candidate, trace):
    """Each cut replaces a prefix of stages. Never combine choices across cuts."""
    sha, base, (end,), _ = _panel(raw, control, peer, candidate)
    if (digest(trace["quality_sha"]) != sha or
            digest(trace["checkpoint_sha256"]) != candidate["checkpoint_sha256"] or
            digest(trace["candidate_sha256"]) != candidate["worker_sha256"]):
        raise ValueError("trace does not match panel, checkpoint or candidate")
    panel = json.loads(raw)
    limit, width = token(trace["max_tokens"]), token(trace["width"])
    stages = trace["stages"]
    if (not isinstance(stages, list) or not stages or
            not all(isinstance(s, str) and s for s in stages) or len(stages) != len(set(stages))):
        raise ValueError("need unique stage names in execution order")
    data = [(q, ref, final) for q, ref, final in zip(
        panel["rows"], peer["rows"], candidate["rows"], strict=True)
        if 0 < len(q["tokens"]) <= limit]
    count = len(data)
    if not count or len(trace["rows"]) != 2 * count:
        raise ValueError("expected two complete passes over the length range")

    cuts = [dict(prefix=i, correct=0, lost_control=0, lost_peer=0,
                 lost_peer_below_max=0, ties=0, changed=0, first_change=0,
                 first_rank_change=0, transitions=0, strict_transitions=0)
            for i in range(len(stages) + 1)]
    constraints = [_TieConstraints() for _ in cuts]
    returned = multiple = unreachable = 0
    for j, (q, ref, final) in enumerate(data):
        key = q["id"]
        row = trace["rows"][j]
        rankings = row["rankings"]
        if (token(row["id"]) != key or row != trace["rows"][-1-j] or
                len(rankings) != len(cuts)):
            raise ValueError("unordered, unstable or incomplete stage trace")
        for ranking in rankings:
            gaps(ranking, width)
        choices = [rank[0][0] for rank in rankings]
        if (choices[0] != base[key] or choices[-1] != end[key] or
                score(row["score"]) != final["score"]):
            raise ValueError("endpoint does not reproduce standalone capture")
        answer = panel["letters"][q["answer"]]
        changes = 0
        rank_changed = False
        for i, (cut, choice, rank) in enumerate(zip(cuts, choices, rankings, strict=True)):
            cut["correct"] += choice == answer
            cut["lost_control"] += base[key] == answer != choice
            cut["lost_peer"] += ref["token"] == answer != choice
            tied = rank[0][1] == rank[1][1]
            cut["ties"] += tied
            if ref["token"] == answer:
                constraints[i].require(key, answer, rank)
            if ref["token"] == answer != choice:
                # If the whole returned list ties, an absent ID could
                # still tie. Count only a demonstrated lower score.
                answer_score = dict(rank).get(answer, rank[-1][1])
                cut["lost_peer_below_max"] += answer_score < rank[0][1]
            if not rank_changed and rank != rankings[0]:
                cut["first_rank_change"] += 1
                rank_changed = True
            cut["changed"] += choice != base[key]
            if i and choices[i-1] != choice:
                cut["transitions"] += 1
                previous = rankings[i-1]
                cut["strict_transitions"] += not tied and previous[0][1] > previous[1][1]
                cut["first_change"] += changes == 0
                changes += 1
        multiple += changes > 1
        returned += changes > 0 and choices[0] == choices[-1]
        unreachable += ref["token"] == answer and answer not in choices
    for cut, ties in zip(cuts, constraints, strict=True):
        cut["peer_order_conflict"] = ties.conflict()
        cut["peer_truncated_ties"] = ties.truncated
    return dict(quality_sha=sha, checkpoint_sha256=trace["checkpoint_sha256"],
                probe_sha256=digest(trace["probe_sha256"]), stages=stages,
                questions=count, max_tokens=limit, width=width, cuts=cuts,
                multiple_changes=multiple, returned_to_control=returned,
                unreachable_peer_answers=unreachable)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "control", "peer", "candidate", "trace"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    with gzip.open(args.trace, "rt", encoding="utf-8") as stream:
        report = evaluate(args.panel.read_bytes(), json.loads(args.control.read_bytes()),
                          json.loads(args.peer.read_bytes()), json.loads(args.candidate.read_bytes()),
                          json.load(stream))
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
