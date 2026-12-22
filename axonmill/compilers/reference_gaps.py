"""Measure source logit gaps where a service peer beat the source's greedy choice."""
import argparse
import hashlib
import json
from pathlib import Path


def compare(panel_bytes, service, original, predict):
    digest = hashlib.sha256(panel_bytes).hexdigest()
    if service["mode"] != "quality" or any(r["panel_sha256"] != digest for r in (service, original)):
        raise ValueError("different quality panel")
    panel = json.loads(panel_bytes)
    seen, differences = set(), []
    for row, test, ref in zip(panel["rows"], service["samples"], original["samples"], strict=True):
        key = row["id"]
        gold = panel["letters"][row["answer"]]
        if key in seen or test["id"] != key or ref["id"] != key or test["answer"] != gold:
            raise ValueError("question order or answer mismatch")
        seen.add(key)
        if test["peer"] != gold or ref["token"] == gold:
            continue
        scores = predict(row["tokens"])
        if scores.ndim != 1 or not scores.isfinite().all() or not 0 <= gold < scores.numel():
            raise ValueError("invalid vocabulary scores")
        if scores.argmax().item() != ref["token"]:
            raise ValueError(f"source prediction changed for {key}")
        differences.append(dict(id=key, source=ref["token"], muxrt=test["local"], correct=gold,
                                gap=(scores.max()-scores[gold]).item(), higher=(scores > scores[gold]).sum().item()))
    if not seen:
        raise ValueError("empty panel")
    return differences


def main():
    import torch
    from .hybrid_export import load_source
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "panel", "service", "original"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model = load_source(args.checkpoint).cuda()

    def predict(tokens):
        ids = torch.tensor([tokens], device="cuda")
        return model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    with torch.inference_mode():
        report = compare(args.panel.read_bytes(), json.loads(args.service.read_bytes()),
                         json.loads(args.original.read_bytes()), predict)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
