"""Check right-padding plans against the original causal graph at the same position."""
import argparse
import json
from pathlib import Path

import torch

from .artifacts import sha
from .retention import token


def compare(rows, expected, predict, tile):
    """Report shape effects separately from same-shape dependence on future IDs."""
    if type(tile) is not int or tile < 1 or not rows:
        raise ValueError("expected a positive tile and nonempty inputs")
    seen = set()
    samples = []
    for row, ref in zip(rows, expected, strict=True):
        key = token(row["id"])
        ids = list(map(token, row["tokens"]))
        if not ids or key in seen or key != token(ref["id"]):
            raise ValueError("empty or misaligned input")
        seen.add(key)
        n = len(ids)
        extra = -n % tile

        def run(suffix):
            scores = predict(ids + suffix, n - 1)
            if (scores.dtype != torch.bfloat16 or scores.ndim != 1 or scores.numel() < 2
                    or not scores.isfinite().all()):
                raise ValueError("invalid BF16 logit vector")
            return scores.clone()

        original = run([])
        chosen = int(original.argmax())
        if chosen != token(ref["token"]):
            raise ValueError(f"unmodified graph differs from reference at {key}")
        padded = run([0] * extra) if extra else original
        alternate = run([1] * extra) if extra else original
        if padded.shape != original.shape or alternate.shape != original.shape:
            raise ValueError("vocabulary size changed")
        samples.append(dict(id=key, length=n, rows=n + extra, original=chosen,
                            padded=int(padded.argmax()), alternate=int(alternate.argmax()),
                            changed_logits=int((original != padded).sum()),
                            suffix_changes=int((padded != alternate).sum()),
                            max_abs=float((original.float() - padded.float()).abs().max())))
    return dict(tile=tile, total=len(samples), extended=sum(s["length"] < s["rows"] for s in samples),
                changed_choices=sum(s["original"] != s["padded"] for s in samples),
                changed_vectors=sum(s["changed_logits"] > 0 for s in samples),
                suffix_sensitive=sum(s["suffix_changes"] > 0 for s in samples), samples=samples)


@torch.no_grad()
def main():
    from . import hybrid_export  # register graph operations
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "panel", "reference"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--tile", required=True, type=int, choices=range(1, 8193), metavar="ROWS")
    args = cli.parse_args()
    reference = json.loads(args.reference.read_bytes())
    panel_sha = sha(args.panel)
    if reference["panel_sha256"] != panel_sha:
        cli.error("different panel")
    model = torch.export.load(args.program).module().cuda()

    def predict(ids, index):
        scores = model(torch.tensor(ids, device="cuda", dtype=torch.long))
        if scores.ndim != 2 or scores.size(0) != len(ids):
            raise ValueError("expected a logit vector for every input row")
        return scores[index]

    result = compare(json.loads(args.panel.read_bytes())["rows"], reference["samples"], predict, args.tile)
    print(json.dumps(dict(program_sha256=sha(args.program), panel_sha256=panel_sha,
                          reference_sha256=sha(args.reference), **result)))
    if result["changed_vectors"] or result["suffix_sensitive"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
