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


def capture_attention(program):
    """Recognize the two attention forms emitted by the decoder exporter."""
    from .decoder_attention import causal_gqa, causal_sdpa
    from .decoder_graph import logical_graph

    forms = {causal_gqa: "eager", causal_sdpa: "sdpa"}
    found = {forms[n.target] for n in logical_graph(program.graph).nodes
             if n.op == "call_function" and n.target in forms}
    if len(found) != 1:
        raise ValueError("ambiguous or missing capture attention")
    return found.pop()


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


def rank_forward(program, prompts, capacity, *, device="cuda"):
    """Apply a single arithmetic policy to the entire unmodified capture."""
    import torch

    rows = []
    with torch.inference_mode():
        for prompt in prompts:
            if not 0 < len(prompt) <= capacity:
                raise ValueError("prompt outside capture capacity")
            ids = torch.tensor(prompt + [0]*(capacity-len(prompt)), device=device)
            logits = program(ids)[len(prompt)-1]
            if (logits.ndim != 1 or logits.dtype != torch.bfloat16 or logits.numel() < 8
                    or not torch.isfinite(logits).all()):
                raise ValueError("invalid captured BF16 logits")
            # Stable order matches the native lowest-index tie break.
            best = logits.argsort(descending=True, stable=True)[:8]
            rows.append([[i, s] for i, s in zip(best.tolist(), logits[best].tolist(), strict=True)])
    return rows


def reduction_controls(program, prompts, capacity, native_rows):
    """Cross BLAS preference and split-K permission without reducing BF16 precision."""
    import hashlib
    import json
    from .node_error import accumulation

    results = []
    # Torch requires cuBLASLt when split-K is disabled.
    for backend, split in (("cublas", True), ("cublaslt", True), ("cublaslt", False)):
        with accumulation((backend, False, split)) as settings:
            if settings["split_k"] != split or settings["reduced_precision"]:
                raise ValueError("requested reduction controls were not applied")
            rows = rank_forward(program, prompts, capacity)
        digest = hashlib.sha256(json.dumps(rows, allow_nan=False).encode()).hexdigest()
        results.append(dict(settings=settings, top8_sha256=digest, ids=[scores[0][0] for scores in rows],
                            different_top8=sum(scores != ref["top_scores"]
                                               for scores, ref in zip(rows, native_rows, strict=True))))
    return results


def audit_reductions(exports, panel, quality_file, trace_file):
    """Compare full-graph BF16 controls with a paired native trace."""
    import hashlib
    import json
    import torch
    from .select_regions import read_report

    data = [read_report(p) for p in (panel, quality_file, trace_file)]
    raw, quality, trace = map(json.loads, data)
    if hashlib.sha256(data[0]).hexdigest() != quality["panel_sha256"]:
        raise ValueError("different panel")
    prompts = [r["tokens"] for r in raw["rows"]]
    native = forward_winners(trace, quality, quality["sources"], prompts)
    pt2, external = verify_sources(exports, quality["sources"])
    program = torch.export.load(pt2).module().cuda()
    controls = reduction_controls(program, prompts, quality["capacity"], trace["rows"])
    for row in controls:
        row["different_winners"] = sum(a != b for a, b in zip(row["ids"], native, strict=True))
    return dict(inputs_sha256=[hashlib.sha256(x).hexdigest() for x in data],
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                sources=quality["sources"], external=external, controls=controls)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Compare full BF16 Torch reduction settings to native scores")
    for key in ("exports", "panel", "quality", "forward_trace"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_reductions(args.exports, args.panel, args.quality, args.forward_trace), allow_nan=False))
