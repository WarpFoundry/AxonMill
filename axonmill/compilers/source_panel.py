"""Replay original BF16 checkpoint predictions before inspecting service choices."""
import argparse
import hashlib
import json
from pathlib import Path

from .retention import token


def verify_manifest(root, raw):
    shards = {p.name for p in root.glob("*.safetensors")}
    expected = {"config.json", "tokenizer.json"} | shards
    seen = set()
    for line in raw.decode().splitlines():
        digest, name = line.split("  ", 1)
        if name in seen or name not in expected | {"model.safetensors.index.json"}:
            raise ValueError("invalid manifest entry")
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"checkpoint changed: {name}")
        seen.add(name)
    if not expected <= seen or not shards:
        raise ValueError("missing checkpoint data")
    index = root / "model.safetensors.index.json"
    if index.exists() and set(json.loads(index.read_bytes())["weight_map"].values()) != shards:
        raise ValueError("index references different shards")
    return hashlib.sha256(raw).hexdigest()


def capture(raw, predict):
    panel = json.loads(raw)
    seen, rows = set(), []
    for q in panel["rows"]:
        key = token(q["id"])
        if key in seen or not q["tokens"]:
            raise ValueError("duplicate or empty request")
        seen.add(key)
        scores = predict([token(i) for i in q["tokens"]])
        if scores.ndim != 1 or scores.numel() < 2 or not scores.isfinite().all():
            raise ValueError("invalid source logits")
        best = scores.argmax().item()
        gold = token(panel["letters"][q["answer"]])
        if gold >= scores.numel():
            raise ValueError("invalid answer token")
        first, second = scores.topk(2).values.tolist()
        rows.append(dict(id=key, token=best, answer=gold, margin=first-second,
                         gap=first-scores[gold].item(), higher=(scores > scores[gold]).sum().item(),
                         logprob=scores.double().log_softmax(0)[best].item()))
    if not rows:
        raise ValueError("empty panel")
    return dict(panel_sha256=hashlib.sha256(raw).hexdigest(), samples=rows)


def main():
    import torch
    import transformers
    from .hybrid_export import load_source

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = verify_manifest(args.checkpoint, args.manifest.read_bytes())
    raw = args.panel.read_bytes()
    tokenizer = hashlib.sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if tokenizer != json.loads(raw)["tokenizer"]:
        raise ValueError("different tokenizer")
    model = load_source(args.checkpoint).cuda()

    def predict(ids):
        inputs = torch.tensor([ids], device="cuda")
        return model(inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    with torch.inference_mode():
        report = capture(raw, predict)
    report.update(checkpoint_sha256=manifest, torch=torch.__version__, transformers=transformers.__version__,
                  tokenizer=tokenizer, device=torch.cuda.get_device_name())
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
