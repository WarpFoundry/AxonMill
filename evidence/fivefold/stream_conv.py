"""Measure a register sliding window for the four-tap normalized prefill convolution."""

import argparse
import json
from pathlib import Path

import torch
import triton
from axonmill.runtime.stream_conv import _windows

from axonmill.runtime.gdn_conv_norm import launch, tile_for
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds


@torch.inference_mode()
def measure(run):
    model = load_worker(run / "packages/base", "window_conv").model.model.language_model
    decoder = model.layers[0]
    layer = decoder.linear_attn
    weights = layer.conv1d.weight
    if weights.size(-1) != 4 or layer.head_k_dim != 128:
        raise ValueError("the register schedule requires four taps and 128 channels per head")
    cases = {}
    for panel in ("short", "long"):
        path = run / "panels" / f"search-{panel}.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        for batch in (1, 4):
            selected = rows[:batch]
            length = max(len(r["input_ids"]) for r in selected)
            ids = torch.tensor([[0]*(length-len(r["input_ids"])) + r["input_ids"] for r in selected], device="cuda")
            h = decoder.input_layernorm(model.embed_tokens(ids))
            qkv, z = layer.in_proj_qkv(h), layer.in_proj_z(h)
            width = qkv.size(-1) // 3
            ref = h.new_empty((3, batch, length, width))
            out = torch.empty_like(ref)
            for layout, x in (("dense", qkv), ("joint", torch.cat([qkv, z], -1)[..., :3*width])):
                regular = lambda: launch(x, weights, ref, tile_for(batch, length))
                regular()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    regular()
                base_ms = milliseconds(graph.replay)
                trials = []
                for streams, channels, steps, warps in ((4,128,4,4), (8,128,4,4), (4,256,4,4),
                                                       (4,512,4,8), (8,256,2,8), (4,256,8,8),
                                                       (2,512,4,4), (8,256,4,8)):
                    for flip in (False, True):
                        grid = (triton.cdiv(length, streams*steps), triton.cdiv(width, channels))
                        grid = (*reversed(grid), batch*3) if flip else (*grid, batch*3)
                        def call():
                            _windows[grid](x, weights, out, length, width, x.stride(1), batch,
                                           streams, channels, steps, flip, num_warps=warps)
                        call()
                        mismatches = (ref != out).sum().item()
                        trial = dict(streams=streams, channels=channels, steps=steps, warps=warps,
                                     channel_first=flip, mismatches=mismatches)
                        if not mismatches:
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g):
                                call()
                            trial["ms"] = milliseconds(g.replay)
                        trials.append(trial)
                after_ms = milliseconds(graph.replay)
                cases[f"{panel}/b{batch}/{layout}"] = dict(baseline_ms=[base_ms, after_ms], trials=trials,
                    width=width, length=length, ids=[r["id"] for r in selected], panel_sha256=digest(path))
                print(panel, batch, layout, base_ms, after_ms,
                      min((r["ms"] for r in trials if "ms" in r),default=None), flush=True)
    return dict(cases=cases, source=digest(run/"packages/base/source.json"), device=torch.cuda.get_device_name(),
                triton=triton.__version__, torch=torch.__version__)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(measure(a.run), indent=2, allow_nan=False) + "\n")
