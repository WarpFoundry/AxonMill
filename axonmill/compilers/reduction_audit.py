"""Compare two BF16 reduction policies on the same trusted Torch Export."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .artifacts import sha
from .hybrid_plan import require
from .retention import token


def check_choices(panel, reference, predict):
    """Compare all greedy choices, including incorrectly answered questions."""
    rows = panel["rows"]
    ids = [token(r["id"]) for r in rows]
    require(ids and len(ids) == len(set(ids)) and
            ids == [token(r["id"]) for r in reference["samples"]], "unaligned questions")
    changed = []
    for row, sample in zip(rows, reference["samples"], strict=True):
        actual = token(predict(row["tokens"]))
        expected = token(sample["token"])
        if actual != expected:
            changed.append(dict(id=row["id"], expected=expected, actual=actual))
    return dict(total=len(rows), changed=changed)


@torch.no_grad()
def verify_source(program, questions, source):
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version("transformers")
    except PackageNotFoundError:
        installed = None
    from . import hybrid_export
    reference = json.loads(source)
    digest = hashlib.sha256(questions).hexdigest()
    require(reference["panel_sha256"] == digest, "different source panel")
    program_sha = sha(program)
    model = torch.export.load(program).module().cuda()

    def choose(ids):
        logits = model(torch.tensor(ids, device="cuda", dtype=torch.long))[-1]
        require(logits.ndim == 1 and logits.dtype == torch.bfloat16 and
                bool(logits.isfinite().all()), "invalid BF16 logits")
        return int(logits.argmax())

    result = check_choices(json.loads(questions), reference, choose)
    require(sha(program) == program_sha, "source program changed during replay")
    return dict(program_sha256=program_sha, panel_sha256=digest,
                reference_sha256=hashlib.sha256(source).hexdigest(),
                operators_sha256=sha(Path(hybrid_export.__file__)),
                torch=torch.__version__, cuda=torch.version.cuda, transformers=installed, scan="fp32-block64",
                gpu=torch.cuda.get_device_name(), cudnn=torch.backends.cudnn.version(),
                allow_bf16_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                **result)


def audit(panel, reference, predict):
    rows = panel["rows"]
    ids = [token(row["id"]) for row in rows]
    require(ids and len(ids) == len(set(ids)) and
            ids == [token(r["id"]) for r in reference["samples"]], "unaligned questions")
    expected = [token(r["token"]) for r in reference["samples"]]
    gold = [token(panel["letters"][r["answer"]]) for r in rows]
    reports = {}
    choices = []
    for policy in (True, False):
        outputs = [predict(r["tokens"], policy) for r in rows]
        tokens = [token(i) for i, _ in outputs]
        choices.append(tokens)
        reports["allowed" if policy else "disabled"] = dict(
            correct=sum(a == b for a, b in zip(tokens, gold)),
            ties=sum(t > 1 for _, t in outputs),
            changed_from_reference=[i for i, a, b in zip(ids, tokens, expected) if a != b],
            tokens=tokens)
    changes = [(i, a, b, g) for i, a, b, g in zip(ids, *choices, gold) if a != b]
    return dict(total=len(rows), policies=reports, changed=len(changes),
                lost=[i for i, a, b, g in changes if a == g],
                gained=[i for i, a, b, g in changes if b == g])


@torch.no_grad()
def main():
    from . import hybrid_export  # register exported operators
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "panel", "reference"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    digest = sha(args.panel)
    require(reference["panel_sha256"] == digest, "different panel")
    model = torch.export.load(args.program).module().cuda()

    def predict(ids, allow):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = allow
        logits = model(torch.tensor(ids, device="cuda", dtype=torch.long))[-1]
        require(logits.ndim == 1 and logits.dtype == torch.bfloat16 and
                bool(logits.isfinite().all()), "invalid BF16 logits")
        return int(logits.argmax()), int((logits == logits.max()).sum())

    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        result = audit(json.loads(args.panel.read_text()), reference, predict)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
    print(json.dumps(dict(program_sha256=sha(args.program), panel_sha256=digest,
                          reference_sha256=sha(args.reference), **result)))


if __name__ == "__main__":
    main()
