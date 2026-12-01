"""Break down exact confirmation KL by source and task, with search-split coverage."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from axonmill.source import digest


def analyze(root, report):
    exact = json.loads(report.read_text())
    by_bank = {}
    for bank in ("flat", "agent"):
        final = root / f"confirm-{bank}.jsonl"
        if digest(final) != exact["files"][bank]:
            raise ValueError("the scored confirmation panel has changed")
        rows = {r["id"]: r for r in map(json.loads, final.read_text().splitlines())}
        search = list(map(json.loads, (root / f"search-{bank}.jsonl").read_text().splitlines()))
        def episode(r):
            return r.get("episode_id") or r["id"]
        if set(map(episode,rows.values())) & set(map(episode,search)):
            raise ValueError("search and confirmation contain the same episode")
        def group(r):
            return r["source"],r["domain"]
        coverage = Counter(map(group,search))
        groups = defaultdict(list)
        for score in exact["scores"]:
            if score["bank"] == bank:
                record = rows.pop(score["id"])
                if len(record["input_ids"]) != score["positions"]:
                    raise ValueError("scored positions differ from the original record")
                groups[group(record)].append(score)
        if rows:
            raise ValueError("confirmation records are missing from the exact report")
        by_bank[bank] = [dict(source=key[0],domain=key[1],search_records=coverage[key],records=len(scores),
                              positions=sum(s["positions"] for s in scores),
                              mean_exact=mean(s["exact"] for s in scores),over_half=sum(s["exact"]>.5 for s in scores))
                         for key,scores in sorted(groups.items())]
    return dict(exact_report_sha256=digest(report),banks=by_bank)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("panel_root","exact","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(analyze(args.panel_root,args.exact),indent=2,allow_nan=False)+"\n")
