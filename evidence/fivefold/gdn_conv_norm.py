"""Test whether depthwise causal convolution and DeltaNet Q/K normalization can share a write."""

import argparse
import json
from pathlib import Path

import torch
import triton
from flashinfer.gdn_kernels.qk_l2norm import normalize_qk

from axonmill.runtime.gdn_conv_norm import _conv_norm
from axonmill.runtime.gdn_conv_layout import _prefill
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds


@torch.inference_mode()
def measure(run, output):
    model = load_worker(run / "packages/base", "conv_norm").model.model.language_model
    decoder = model.layers[0]
    layer = decoder.linear_attn
    report = dict(device=torch.cuda.get_device_name(), cases={},
                  source=json.loads((run / "packages/base/source.json").read_text()))
    for panel in ("short", "long"):
        path = run / "panels" / f"search-{panel}.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))[:4]
        for batch in (1, 4):
            selected = rows[:batch]
            length = max(len(r["input_ids"]) for r in selected)
            ids = torch.tensor([[0] * (length - len(r["input_ids"])) + r["input_ids"] for r in selected],
                               device=model.device)
            mixed = layer.in_proj_qkv(decoder.input_layernorm(model.embed_tokens(ids))).contiguous()
            inp = mixed.transpose(1, 2)
            weight = layer.conv1d.weight
            _, _, channels = mixed.shape
            width, dim, taps = channels // 3, layer.head_k_dim, weight.size(-1)
            buf = mixed.new_empty((3, batch, length, width))
            result = torch.empty_like(buf)
            def original():
                _prefill[(triton.cdiv(length, 16), triton.cdiv(width, 64), batch * 3)](
                    inp, weight, buf, length, batch, width, *inp.stride(), taps, 16, 64)
                q, k, _ = buf.view(3, -1, width // dim, dim).unbind()
                return normalize_qk(q, k)
            original()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                qref, kref = original()
            graph.replay()
            prior_ms = milliseconds(graph.replay)
            refs = [qref.reshape_as(buf[0]), kref.reshape_as(buf[1]), buf[2]]
            trials = []
            for bt, bc, warps in ((4, 128, 4), (8, 128, 4), (16, 128, 4), (8, 256, 4),
                                   (16, 256, 8), (8, 512, 8), (32, 256, 8)):
                def fused():
                    _conv_norm[(triton.cdiv(length, bt), triton.cdiv(width, bc), batch * 3)](
                        mixed, weight, result, length, width, batch, taps, dim, bt, bc, num_warps=warps)
                fused()
                fg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(fg):
                    fused()
                fg.replay()
                error = [ref.float() - value.float() for ref, value in zip(refs, result, strict=True)]
                trials.append(dict(bt=bt, bc=bc, warps=warps, ms=milliseconds(fg.replay),
                                   max_abs=[e.abs().max().item() for e in error],
                                   relative_l2=[(e.norm() / r.float().norm()).item() for e, r in zip(error, refs, strict=True)]))
            case = dict(panel_sha256=digest(path), ids=[r["id"] for r in selected], length=length,
                        reference_ms=prior_ms, trials=trials)
            print(panel, batch, prior_ms, min(trials, key=lambda trial: trial["ms"]), flush=True)
            report["cases"][f"{panel}/b{batch}"] = case
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.run, args.output)
