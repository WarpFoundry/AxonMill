"""Check an exported BF16 decoder against its source at identical input shapes."""

from .artifacts import sha


def verify_sources(exports, expected):
    from .check_standard_onnx import audit

    pt2 = exports / "decoder.pt2"
    onnx = audit(exports / "decoder.onnx")
    if {"onnx": onnx["sha256"], "pt2": sha(pt2)} != expected:
        raise ValueError("exports differ from the paired deployment")
    return pt2, onnx["external_sha256"]


def check_replacement(quality, pair):
    """Compare a new PT2 lowering only when the ONNX witness and native plan agree."""
    original = quality["identities"]["onnx"]
    if (pair["schema"] != "decoder-pair-v1" or pair["sources"]["onnx"] != quality["sources"]["onnx"]
            or pair["files"]["package/muxrt_model.json"] != original["manifest_sha256"]
            or pair["files"]["package/weights.bin"] != original["weights_sha256"]):
        raise ValueError("different ONNX source, native graph or weights")
    return pair["sources"]


def probe(model, program, tokens, capacity, *, device="cuda"):
    import torch

    if not 0 < len(tokens) <= capacity:
        raise ValueError("prompt outside capture capacity")
    ids = torch.tensor(tokens + [0] * (capacity - len(tokens)), device=device)
    end = len(tokens) - 1
    with torch.inference_mode():
        source = model(ids[None], use_cache=False).logits[0, end].clone()
        capture = program(ids)[end].clone()
        if (source.ndim != 1 or source.shape != capture.shape or source.dtype != torch.bfloat16
                or capture.dtype != source.dtype or not torch.isfinite(source).all()
                or not torch.isfinite(capture).all()):
            raise ValueError("invalid BF16 score vectors")
        delta = (source.float() - capture.float()).abs()
        return int(source.argmax()), int(capture.argmax()), int(delta.count_nonzero()), float(delta.max())


def forward_winners(trace, quality, sources, prompts):
    """Validate a paired full-forward control before comparing greedy winners."""
    import math

    identity = quality["identities"]["onnx"]
    fields = ("checkpoint_sha256", "config_sha256", "weights_sha256", "verified_parameters")
    if (trace["panel"] != quality["panel_sha256"] or trace["host"] != quality["host_sha256"]
            or trace["capacity"] != quality["capacity"] or trace["sources"] != sources
            or set(trace["mappings"]) != {"onnx", "pt2"} or len(set(trace["mappings"].values())) != 2
            or any(trace["audit"][key] != identity[key] for key in fields)):
        raise ValueError("different native forward inputs")
    winners = []
    for prompt, row in zip(prompts, trace["rows"], strict=True):
        scores = row["top_scores"]
        if (not 0 < len(prompt) <= trace["capacity"] or row["position"] != len(prompt)-1
                or len(scores) != 8 or len({k for k, _ in scores}) != 8
                or any(type(k) is not int or k < 0 or type(v) not in (int, float) or not math.isfinite(v)
                       for k, v in scores)
                or scores != sorted(scores, key=lambda x: (-x[1], x[0]))):
            raise ValueError("invalid full-forward position or scores")
        winners.append(scores[0][0])
    return winners
