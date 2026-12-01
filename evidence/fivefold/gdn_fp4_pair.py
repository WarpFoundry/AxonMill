"""Screen a joint NVFP4 QKV/Z projection on full-model outputs and real prefill shapes."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import save_file

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds
from .prefill_rank import panel
from .svd_model import fit


def install(layer, replacement, index, active, calls):
    ordinary = layer.prefill_input_pair
    widths = (layer.in_proj_qkv.out_features, layer.in_proj_z.out_features)
    def project(x):
        if index not in active:
            return ordinary(x)
        calls[index] += 1
        return replacement(x).split(widths, dim=-1)
    layer.prefill_input_pair = project


@torch.inference_mode()
def screen(run, candidate, export):
    start = monotonic()
    torch.manual_seed(418)
    paths = {"base": run / "packages/base", "candidate": run / "packages" / candidate}
    teacher, model = [load_worker(p, role).model for role, p in paths.items()]
    source = teacher.model.language_model
    dest = model.model.language_model.layers
    layers = {i: decoder.linear_attn for i, decoder in enumerate(source.layers) if decoder.layer_type == "linear_attention"}
    order = sorted(layers, reverse=True)
    active, calls = set(), dict.fromkeys(order, 0)
    calibration, checks, records, hashes = {}, {}, {}, {}
    for bank in ("flat", "agent"):
        path = run / "fidelity-panels" / f"search-{bank}.jsonl"
        hashes[bank] = digest(path)
        rows = panel(path, 12, 12)
        checks[bank] = rows["check"]
        records[bank] = [r["id"] for r in rows["fit"]]
        xs = {i: [] for i in layers}
        def hook(i):
            def capture(module, args):
                x = args[0].flatten(0, -2)
                pos = torch.linspace(0, len(x)-1, min(len(x), 256), device=x.device).long()
                xs[i].append(x[pos])
            return capture
        handles = [l.in_proj_qkv.register_forward_pre_hook(hook(i)) for i, l in layers.items()]
        try:
            for row in rows["fit"]:
                source(input_ids=torch.tensor([row["input_ids"][:1536]], device="cuda"), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        calibration[bank] = {i: torch.cat(xs[i]) for i in layers}
    weights, timings = {}, {}
    for i, layer in layers.items():
        w = torch.cat([layer.in_proj_qkv.weight, layer.in_proj_z.weight])
        xs = [calibration[b][i] for b in checks]
        fn, factors = fit(w, xs, 32, "residual-regression")
        target = dest[i].linear_attn
        if i == order[0]:
            pool = torch.cat(xs)
            for m in (320, 1024, 1216, 4096):
                x = pool[torch.arange(m, device="cuda") % len(pool)].view(1, m, -1)
                sample = {}
                for name, op in (("separate_fp8", target.prefill_input_pair), ("joint_fp4", fn)):
                    op(x)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        op(x)
                    sample[name] = milliseconds(graph.replay)
                timings[m] = sample
        install(target, fn, i, active, calls)
        if export:
            weights.update({f"model.language_model.layers.{i}.linear_attn.{k}": v.cpu().contiguous()
                            for k, v in factors.items()})
    if export:
        meta = dict(source=digest(paths["candidate"]/"source.json"), fp8=digest(paths["candidate"]/"fp8.safetensors"),
                    rank=32, projection="gdn-input-pair", order=order, panels=hashes, fit_ids=records)
        save_file(weights, export, metadata={"calibration": json.dumps(meta, sort_keys=True)})
    del weights, calibration
    counts = sorted(set(min(n, len(order)) for n in (0, 1, 3, 6, 12, len(order))))
    quality = {}
    for bank, rows in checks.items():
        scores = []
        for row in rows:
            ids = torch.tensor([row["input_ids"][:2048]], device="cuda")
            n = ids.size(1)
            h = teacher.base_model(input_ids=ids, use_cache=False).last_hidden_state[0]
            alternatives = {}
            for count in counts:
                active.clear()
                active.update(order[:count])
                old = calls.copy()
                alternatives[count] = model.base_model(input_ids=ids, use_cache=False).last_hidden_state[0]
                if any(calls[i]-old[i] != int(i in active and n >= 64) for i in order):
                    raise ValueError("recurrence projection dispatch mismatch")
            sums = dict.fromkeys(counts, 0.)
            for j in range(0, n, 96):
                q = teacher.get_output_embeddings()(h[j:j+96]).float().log_softmax(-1)
                prob = q.exp()
                for count, hidden in alternatives.items():
                    pred = model.get_output_embeddings()(hidden[j:j+96]).float().log_softmax(-1)
                    sums[count] += (prob*(q-pred)).sum(dtype=torch.float64).item()
            scores.append(dict(id=row["id"], positions=n, mean_kl={c:s/n for c,s in sums.items()}))
        means = {c:sum(r["mean_kl"][c] for r in scores)/len(scores) for c in counts}
        print(bank, means, flush=True)
        quality[bank] = dict(means=means, scores=scores)
    return dict(device=torch.cuda.get_device_name(), packages={k:package_hashes(p) for k,p in paths.items()},
                seconds=monotonic()-start, panel_sha256=hashes, fit_ids=records, order=order,
                qualification="Search split, all vocabulary entries, first 2048 positions of each check record",
                rank=32, timings_ms=timings, timing_layer=order[0], quality=quality)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("candidate")
    ap.add_argument("output", type=Path)
    ap.add_argument("--export", type=Path)
    args = ap.parse_args()
    args.output.write_text(json.dumps(screen(args.run, args.candidate, args.export), indent=2, allow_nan=False)+"\n")
