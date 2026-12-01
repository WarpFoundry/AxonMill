"""Measure full-vocabulary model KL while changing the number of compensated FP4 MLPs."""

import argparse
import json
import time
from pathlib import Path

import torch
from flashinfer.gemm.gemm_svdquant import mm_nvfp4_svdquant
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4

from axonmill.compilers.nvfp4_scales import pack_fitted
from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_rank import panel


def fit(weight, xs, rank, fit_method="subspace", targets=None):
    w = weight.float()
    y = torch.cat([(x.float() @ w.T) / (2 * len(x)) ** 0.5 for x in xs])
    _, _, directions = torch.svd_lowrank(y, q=rank + 16, niter=3)
    up = directions[:, :rank].contiguous()
    down = (w.T @ up).contiguous()
    residual = (w - up @ down.T).bfloat16()
    scale = w.new_tensor([max(x.abs().amax().item() for x in xs) / 2688])
    if fit_method == "subspace":
        pack = {k: v.cuda() for k, v in pack_fitted(residual).items()}
    else:
        from .activation_fit import pack_correlated, unpack

        batches = []
        for batch in xs:
            sf, a = triton_quantize_nvfp4(batch, scale)
            batches.append((batch.float(), unpack(a, sf, scale)))
        if fit_method == "correlated-residual":
            # Compensate each quantized 16-channel block in the remaining input
            # channels, using the covariance actually seen by the hardware GEMM.
            xq = torch.cat([q * (0.5 / len(q)) ** 0.5 for _, q in batches])
            pack = pack_correlated(residual, None, xq, .05, False)
        elif fit_method == "residual-regression":
            pack = {k: v.cuda() for k, v in pack_fitted(residual).items()}
        else:
            raise ValueError(f"unknown fit method: {fit_method}")
        # Fit the BF16 factors to the error remaining in both quantized operands.
        residual_weight = unpack(pack["codes"], pack["blocks"], pack["scale"])
        covariance = w.new_zeros(w.size(1), w.size(1))
        cross = torch.zeros_like(w.T, memory_format=torch.contiguous_format)
        for bank, (x, xq) in enumerate(batches):
            desired = x if targets is None else targets[bank]
            difference = desired @ w.T - xq @ residual_weight.T - (x @ down) @ up.T
            normalization = 0.5 / len(x)
            covariance.addmm_(x.T, x, alpha=normalization)
            cross.addmm_(x.T, difference, alpha=normalization)
        covariance.diagonal().add_(.05 * covariance.diagonal().mean())
        chol = torch.linalg.cholesky(covariance)
        whitened = (chol.T @ down) @ up.T + torch.linalg.solve_triangular(chol, cross, upper=False)
        vectors, values, outputs = torch.svd_lowrank(whitened, q=rank + 16, niter=3)
        gain = values[:rank].sqrt()
        down = torch.linalg.solve_triangular(chol.T, vectors[:, :rank], upper=True) * gain
        up = (outputs[:, :rank] * gain).contiguous()
    alpha = (pack["scale"] * scale).contiguous()
    left = (up / alpha).bfloat16().contiguous()
    down = down.bfloat16()
    def project(x):
        k = x.size(-1)
        rows = x.view(-1, k)
        sf, codes = triton_quantize_nvfp4(rows, scale)
        out = mm_nvfp4_svdquant(codes, pack["codes"], sf.view(torch.uint8).flatten(),
                                pack["blocks"].view(torch.uint8), alpha, rows @ down, left, backend="cute-dsl")
        return out.view(*x.shape[:-1], out.size(-1))
    return project, dict(codes=pack["codes"], blocks=pack["blocks"], scale=scale, alpha=alpha, down=down, up=left)


def fit_input_layout(weight, samples, rank, method, layout):
    if layout == "original":
        return fit(weight, samples, rank, method)

    if layout in ("hadamard16", "hadamard64"):
        from axonmill.runtime.block_rotation import rotate
        group = int(layout.removeprefix("hadamard"))
        rng = torch.Generator(device=weight.device).manual_seed(2371)
        signs = torch.randint(0, 2, (weight.size(-1),), device=weight.device, generator=rng, dtype=torch.int8) * 2 - 1
        projected, factors = fit(rotate(weight, signs, group), [rotate(x, signs, group) for x in samples], rank, method)
        return lambda x: projected(rotate(x, signs, group)), factors

    # Estimate each channel's scale from both banks, weighting banks equally.
    rms = torch.stack([x.float().square().mean(0) for x in samples]).mean(0).sqrt()
    wrms = weight.float().square().mean(0).sqrt()
    ratio = rms.clamp_min(1e-8).log2() - wrms.clamp_min(1e-8).log2()
    # A common power-of-two factor does not change relative channel magnitudes.
    center = ratio.median()
    exponent = (0.5 * (ratio - center)).round().clamp(-6, 6)
    scale = torch.exp2(exponent).to(weight.dtype)
    if layout == "ordered":
        scale = torch.ones_like(scale)
    if layout == "balanced":
        order = torch.arange(scale.numel(), device=scale.device)
    else:
        order = torch.argsort(rms / scale.float(), stable=True)
    adjusted = (weight * scale).index_select(1, order).contiguous()
    inverse = scale.reciprocal().index_select(0, order)
    def transform(x):
        return x.index_select(-1, order) * inverse
    fn, factors = fit(adjusted, [transform(x) for x in samples], rank, method)
    def project(x):
        return fn(transform(x))
    return project, factors


@torch.inference_mode()
def study(run, candidate, ranking, export=None, fit_method="subspace", input_layout="original", teacher_mix=None):
    if teacher_mix is not None and (not 0 <= teacher_mix <= 1 or input_layout != "original" or fit_method == "subspace"):
        raise ValueError("sequential regression needs a teacher fraction from zero to one and the original channel layout")
    if input_layout != "original" and export is not None:
        raise ValueError("export requires a package runtime that applies the calibrated input layout")

    start = time.monotonic()
    torch.manual_seed(418)
    root = run / "packages"
    workers = [load_worker(root / name, label) for name, label in (("base", "base"), (candidate, "candidate"))]
    teacher, model = [w.model for w in workers]
    source_layers, dest_layers = [m.model.language_model.layers for m in (teacher, model)]
    sensitivity = json.loads(ranking.read_text())
    order = [int(n.split(".")[3]) for n in sensitivity["ranked"]]
    if sorted(order) != list(range(len(source_layers))):
        raise ValueError("ranked overlay list does not cover the supplied architecture")
    data, calibration, ids, hashes, fit_tokens = {}, {}, {}, {}, {}
    for bank in ("flat", "agent"):
        path = run / "fidelity-panels" / f"search-{bank}.jsonl"
        hashes[bank] = digest(path)
        if hashes[bank] != sensitivity["panels"][bank]:
            raise ValueError("the layer ranking belongs to different calibration panels")
        samples = panel(path, 12, 12)
        data[bank] = samples["check"]
        fit_tokens[bank] = [r["input_ids"][:1536] for r in samples["fit"]]
        ids[bank] = [r["id"] for r in samples["fit"]]
        activations = [[] for _ in source_layers]
        def hook(i):
            def store(module, args):
                x = args[0].flatten(0, -2)
                ix = torch.linspace(0, len(x) - 1, min(len(x), 256), device=x.device).long()
                activations[i].append(x[ix])
            return store
        handles = [op.mlp.gate_proj.register_forward_pre_hook(hook(i)) for i, op in enumerate(source_layers)]
        try:
            for row in samples["fit"]:
                inputs = torch.tensor([row["input_ids"][:1536]], device="cuda")
                teacher.base_model(input_ids=inputs, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        calibration[bank] = [torch.cat(rows) for rows in activations]
    enabled = set()
    calls = [0 for _ in dest_layers]
    def replacement(i, projected, stock):
        def forward(x):
            if i not in enabled:
                return stock(x)
            calls[i] += 1
            return projected(x)
        return forward
    artifact = {}
    if teacher_mix is not None:
        from .sequential_inputs import capture_inputs
    for i, (src, dest) in enumerate(zip(source_layers, dest_layers, strict=True)):
        weight = torch.cat([src.mlp.gate_proj.weight, src.mlp.up_proj.weight])
        teachers = [calibration[b][i] for b in data]
        if teacher_mix is None:
            projected, factors = fit_input_layout(weight, teachers, 32, fit_method, input_layout)
        else:
            students = [capture_inputs(model.base_model, dest.mlp, fit_tokens[b]) for b in data]
            targets = [s.float().lerp(t.float(), teacher_mix) for s, t in zip(students, teachers, strict=True)]
            projected, factors = fit(weight, students, 32, fit_method, targets)
            enabled.add(i)
        if export is not None:
            for key, tensor in factors.items():
                artifact[f"model.language_model.layers.{i}.mlp.gate_up.{key}"] = tensor.cpu().contiguous()
        dest.mlp.gate_up.forward = replacement(i, projected, dest.mlp.gate_up.forward)
    if export is not None:
        from safetensors.torch import save_file
        meta = dict(source=digest(root / candidate / "source.json"), fp8=digest(root / candidate / "fp8.safetensors"),
                    rank=32, fit_method=fit_method, teacher_mix=teacher_mix, names=[f"model.language_model.layers.{i}.mlp.gate_up" for i in order],
                    panels=hashes, episodes=ids, seed=418)
        save_file(artifact, export, metadata={"calibration": json.dumps(meta, sort_keys=True)})
    del calibration, artifact
    counts = (0, 3, 6, 12, len(order))
    banks = {}
    for bank, records in data.items():
        results = []
        for row in records:
            # Long sequences use the production tiled MLP path. Keep every position of the measured prefix.
            length = min(2048, len(row["input_ids"]))
            tokens = torch.tensor([row["input_ids"][:length]], device="cuda")
            base_h = teacher.base_model(input_ids=tokens, use_cache=False).last_hidden_state[0]
            hidden = {}
            for count in counts:
                enabled = set(order[:count])
                before = calls.copy()
                hidden[count] = model.base_model(input_ids=tokens, use_cache=False).last_hidden_state[0]
                if [a - b for a, b in zip(calls, before)] != [int(i in enabled) for i in range(len(order))]:
                    raise ValueError("a selected projection did not execute")
            sums = {c: 0. for c in counts}
            for i in range(0, length, 96):
                p = teacher.get_output_embeddings()(base_h[i:i+96]).float().log_softmax(-1)
                prob = p.exp()
                for count in counts:
                    q = model.get_output_embeddings()(hidden[count][i:i+96]).float().log_softmax(-1)
                    sums[count] += (prob * (p - q)).sum(dtype=torch.float64).item()
            results.append(dict(id=row["id"], positions=length, original_positions=len(row["input_ids"]),
                                kl={c: total / length for c, total in sums.items()}))
        banks[bank] = dict(scores=results, means={c:sum(r["kl"][c] for r in results)/len(results) for c in counts})
        print(bank,banks[bank]["means"],flush=True)
    return dict(banks=banks, fit_episodes=ids, seed=418, rank=32, fit_method=fit_method, input_layout=input_layout, teacher_mix=teacher_mix, panel_sha256=hashes, ranking_sha256=digest(ranking),
                order=order, packages={n:package_hashes(root/n) for n in ("base", candidate)}, seconds=time.monotonic() - start,
                method="One real prefix per forward, every logit, up to 2048 tokens, separate calibration episodes",
                device=torch.cuda.get_device_name())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("candidate")
    ap.add_argument("ranking", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--export", type=Path)
    ap.add_argument("--fit-method", choices=("subspace", "residual-regression", "correlated-residual"), default="subspace")
    ap.add_argument("--input-layout", choices=("original", "balanced", "ordered", "balanced-ordered", "hadamard16", "hadamard64"), default="original")
    ap.add_argument("--teacher-mix", type=float, help="fit each projection on its quantized prefix; target this fraction of the aligned BF16 input")
    a = ap.parse_args()
    a.output.write_text(json.dumps(study(a.run, a.candidate, a.ranking, a.export, a.fit_method, a.input_layout, a.teacher_mix), indent=2, allow_nan=False) + "\n")
