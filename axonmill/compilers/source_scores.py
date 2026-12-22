"""Capture normalized source scores for independently chosen service tokens."""
import argparse
import hashlib
import json
from pathlib import Path

from .retention import token


def capture(raw, source, runs, predict):
    digest = hashlib.sha256(raw).hexdigest()
    panel = json.loads(raw)
    if not runs or not panel["rows"] or source["panel_sha256"] != digest or any(
        r["mode"] != "quality" or r["panel_sha256"] != digest or r["peer"] == "self" for r in runs
    ):
        raise ValueError("missing or mismatched panel")
    seen, rows = set(), []
    for q, original, *paired in zip(panel["rows"], source["samples"],
                                    *(r["samples"] for r in runs), strict=True):
        key = token(q["id"])
        if key in seen or token(original["id"]) != key or any(
            token(p["id"]) != key or token(p["answer"]) != panel["letters"][q["answer"]] for p in paired
        ):
            raise ValueError("duplicate, reordered or relabelled input")
        seen.add(key)
        chosen = token(original["token"])
        ids = sorted({chosen} | {token(p[side]) for p in paired for side in ("local", "peer")})
        logits = predict(q["tokens"])
        if logits.ndim != 1 or ids[-1] >= logits.numel() or not logits.isfinite().all():
            raise ValueError("invalid source logits")
        if logits.argmax().item() != chosen:
            raise ValueError(f"source changed at {key}")
        normalized = logits.double().log_softmax(0)
        rows.append(dict(id=key, token=chosen, scores=[[i, normalized[i].item()] for i in ids]))
    return dict(panel_sha256=digest, samples=rows)


def main():
    import torch
    from .hybrid_export import load_source
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "panel", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    model = load_source(args.checkpoint).cuda()

    def predict(tokens):
        ids = torch.tensor([tokens], device="cuda")
        return model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    with torch.inference_mode():
        report = capture(args.panel.read_bytes(), json.loads(args.source.read_bytes()),
                         [json.loads(p.read_bytes()) for p in args.runs], predict)
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()
