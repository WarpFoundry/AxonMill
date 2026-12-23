"""Replay the classifier diagnostics against pinned native and peer captures."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

from axonmill.compilers.classifier_rounding import evaluate


def peer(path):
    doc = json.loads(path.read_bytes())
    return dict(quality_sha=doc["panel_sha256"], tokenizer=doc["text_tokenizer_sha256"],
                rows=[dict(id=r["id"], answer=r["answer"], token=r["peer"],
                           score=r["peer_logprob"]) for r in doc["samples"]])


def main(muxrt, questions):
    here = Path(__file__).resolve().parent
    evidence = muxrt / "replays/evidence/graph-checkpoint"
    base = evidence / "hyperflare-bf16"
    direct = base / "direct-2b-4b"
    results = {}
    for size in ("0.8", "2", "4"):
        if size == "0.8":
            path = base / "installed-0efcfcf2/bundle/paired"
            peers = [peer(path / graph / "quality.json") for graph in ("pt2", "onnx")]
            source = json.loads((evidence / "hyperflare-baseline/samples.json").read_bytes())
            manifest = "".join(f"{v}  {k}\n" for k, v in source["local_source_sha256"].items()).encode()
        else:
            manifest = (direct / f"checkpoint{size}.sha256").read_bytes()
            peers = [json.loads((root / f"peer{size}.json").read_bytes())
                     for root in (base / "rebuilt-cores" / size, direct)]
            if size == "2":
                peers.extend(peer(base / "paired-2b" / profile / graph / "quality.json")
                             for profile in ("base", "full") for graph in ("pt2", "onnx"))
        original = json.loads((base / "warp-tiles" / f"local{size}.json").read_bytes())
        with gzip.open(here / f"{size}.json.gz") as f:
            data = json.load(f)
        results[size] = evaluate(questions.read_bytes(), hashlib.sha256(manifest).hexdigest(),
                                 original, data["capture"], data["groups"], peers)
    if len({item["probe"] for item in results.values()}) != 1:
        raise ValueError("expected a shared probe")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
