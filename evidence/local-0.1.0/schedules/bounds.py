"""Recompute archive bounds without deriving a routing table.

From the AxonMill source root, set PYTHONPATH=. and pass the MuxRT
hyperflare-bf16 directory and the original questions.json, in that order.
"""
import hashlib
import json
from pathlib import Path
import sys

from axonmill.compilers.retention import answer_signature, screen, verified_capture
from axonmill.compilers.graph_trial import shape_bounds


root = Path(sys.argv[1])
panel = Path(sys.argv[2]).read_bytes()
labels = json.loads(panel)
bundle = root / "local-0.2.0/bundle"


def checked(manifest):
    for line in manifest.read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        raw = (root / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(path)
        yield path, json.loads(raw)


history = [verified_capture(report, labels["tokenizer"])
           for _, report in checked(bundle / "history.sha256")]
peers = [verified_capture(json.loads((bundle / "paired" / g / "quality.json").read_bytes()),
                          labels["tokenizer"]) for g in ("pt2", "onnx")]
candidates = dict(checked(Path(__file__).with_name("candidates.sha256")))
source = json.loads((root / "graphs/reloaded.json").read_bytes())
result = screen(panel, source, peers, candidates, history=history)

rows = labels["rows"]
gold = {r["id"]: labels["letters"][r["answer"]] for r in rows}
def correct(c):
    return {r["id"] for r in c["answers"] if r["token"] == gold[r["id"]]}

prior = correct(candidates["local-0.2.0/report-08.quality"])
strict = {k: {"lost": sorted(set(v["lost"]) | (prior - correct(candidates[k])))}
          for k, v in result["candidates"].items()}
groups = {}
for row in rows:
    groups.setdefault(len(row["tokens"]), set()).add(row["id"])
losses = [set(c["lost"]) for c in strict.values()]
exact = [min(len(group & lost) for lost in losses) for group in groups.values()]
print(json.dumps(dict(
    panel_sha256=result["panel_sha256"],
    captures=len(history)+len(peers),
    required=result["required"],
    signatures=len({answer_signature(c["answers"]) for c in candidates.values()}),
    historical=shape_bounds(rows, result["candidates"], 16),
    also_preserve_local=shape_bounds(rows, strict, 16),
    exact_length_with_local=dict(groups=len(groups), minimum_lost=sum(exact)),
), indent=2))
