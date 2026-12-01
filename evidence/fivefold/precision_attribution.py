"""Isolate prefill activation clipping and weight precision on held-out search episodes."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_rank import panel


@torch.inference_mode()
def measure(package, panels):
    base = load_worker(package, "base").model
    variant = load_worker(package, "isolation").model
    body = variant.model.language_model
    plan = ["bf16", "fp8-weights", "fp8-acts", "fp8-both", "fp8-low-gain", "fp8-low-gain-mlp4"]
    current = "bf16"
    clips = {}

    def install(op, name, pair_scale=None, four=False):
        w = op.weight.float()
        scale = w.abs().max() / 448 if pair_scale is None else pair_scale
        q8 = ((w / scale).to(torch.float8_e4m3fn).float() * scale).bfloat16()
        if four:
            from .activation_fit import unpack
            from axonmill.compilers.nvfp4_scales import pack_fitted
            p = {k: v.cuda() for k, v in pack_fitted(op.weight).items()}
            q4 = unpack(p["codes"], p["blocks"], p["scale"]).bfloat16()

        def forward(x):
            w8 = current != "fp8-acts"
            if current not in ("fp8-weights", "bf16"):
                if current == "fp8-both":
                    peak = x.abs().amax()
                    over = (x.abs() > 112).sum()
                    previous = clips.get(name)
                    clips[name] = (peak, over) if previous is None else (torch.maximum(previous[0], peak), previous[1] + over)
                gain = .125 if current.startswith("fp8-low-gain") else 4.
                codes = (x.float() * gain).clamp(-448,448).to(torch.float8_e4m3fn)
                x = codes.to(torch.bfloat16) / gain
            weight = q8 if w8 and current != "bf16" else op.weight
            if four and current == "fp8-low-gain-mlp4":
                weight = q4
            return F.linear(x, weight)
        op.forward = forward
    for i, layer in enumerate(body.layers):
        mlp = layer.mlp
        scale = torch.maximum(mlp.gate_proj.weight.abs().amax(), mlp.up_proj.weight.abs().amax()).float() / 448
        for p in ("gate_proj", "up_proj", "down_proj"):
            install(getattr(mlp, p), f"{i}/mlp/{p}", scale if p != "down_proj" else None, four=p != "down_proj")
        if layer.layer_type == "full_attention":
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                install(getattr(layer.self_attn, p), f"{i}/self/{p}")
        else:
            for p in ("in_proj_qkv", "in_proj_z", "out_proj"):
                install(getattr(layer.linear_attn, p), f"{i}/gdn/{p}")
    scores, hashes = {}, {}
    for bank in ("flat", "agent"):
        path = panels / f"search-{bank}.jsonl"
        hashes[bank] = digest(path)
        scores[bank] = []
        for row in panel(path, 12, 6)["check"]:
            ids = torch.tensor([row["input_ids"][:1536]], device="cuda")
            ix = torch.linspace(0, ids.size(1) - 1, min(96, ids.size(1)), device="cuda").long()
            p = base(input_ids=ids, logits_to_keep=ix, use_cache=False).logits.float().log_softmax(-1)
            stats = {}
            for current in plan:
                q = variant(input_ids=ids, logits_to_keep=ix, use_cache=False).logits.float().log_softmax(-1)
                stats[current] = (p.exp() * (p - q)).sum(-1).mean().item()
            scores[bank].append(dict(id=row["id"], length=ids.size(1), positions=len(ix), means=stats))
        print(bank,{k:sum(r["means"][k] for r in scores[bank])/len(scores[bank]) for k in plan},flush=True)
    return dict(panel_sha256=hashes, source=json.loads((package/"source.json").read_text()), device=torch.cuda.get_device_name(),
                method="BF16 GEMM on fake-quantized inputs and weights, unchanged original recurrence; FP4 gate/up uses FP8 activations",
                scores=scores, clipping={k:dict(peak=v[0].item(), above_112=v[1].item()) for k,v in clips.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "panels", "output"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    a.output.write_text(json.dumps(measure(a.base, a.panels), indent=2, allow_nan=False) + "\n")
