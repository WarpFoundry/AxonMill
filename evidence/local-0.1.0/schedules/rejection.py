"""Replay the complete historical decisions using the negative-only offline check."""
import hashlib
import json
from pathlib import Path
import sys

from axonmill.compilers.rejection import reject
from axonmill.compilers.retention import screen


def main(root, panel):
    raw = panel.read_bytes()
    bundle = root / "local-0.2.0/bundle"

    def checked(manifest):
        for line in manifest.read_text().splitlines():
            stamp, path = line.split(maxsplit=1)
            data = (root / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != stamp:
                raise ValueError(path)
            yield path, json.loads(data)

    peers = [json.loads((bundle / "paired" / graph / "quality.json").read_bytes())
             for graph in ("pt2", "onnx")]
    history = [entry for _, entry in checked(bundle / "history.sha256")]
    candidates = dict(checked(Path(__file__).with_name("candidates.sha256")))
    source = json.loads((root / "graphs/reloaded.json").read_bytes())
    full = screen(raw, source, peers, candidates, history=history)
    questions = json.loads(raw)["rows"]
    counts = {}
    for name, report in candidates.items():
        outputs = {tuple(q["tokens"]): r["token"]
                   for q, r in zip(questions, report["answers"], strict=True)}
        if len(outputs) != len(questions):
            raise ValueError("ambiguous replay")
        result = reject(raw, source, peers, outputs.__getitem__, history=history)
        misses = full["candidates"][name]["lost"]
        if (result["required"] != full["required"]
                or bool(misses) != (result["status"] == "rejected")
                or (misses and result["first_loss"] not in misses)):
            raise ValueError(name)
        counts[name] = result["checked"]
    print(json.dumps(dict(panel_sha256=full["panel_sha256"], required=full["required"],
                          trials=len(counts), checked=sum(counts.values()),
                          exhaustive=full["required"] * len(counts),
                          max_checked=max(counts.values())), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
