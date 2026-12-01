"""Fit additional FP4 columns for high-error blocks and run the correction in the same GEMM."""

import argparse
import json
from pathlib import Path

import torch
import triton
from torchao.prototype.mx_formats.utils import from_blocked, to_blocked

from axonmill.compilers.nvfp4_scales import _fit
from axonmill.package import package_hashes
from axonmill.runtime.blockscaled_matmul import Matmul
from axonmill.runtime.nvfp4_down import Down
from axonmill.runtime.residual_columns import encode, projection
from axonmill.source import digest

from .activation_fit import pack_correlated, quantized_inputs, unpack
from .down_channel_groups import collect_pairs, product
from .exact_bank import load_worker
from .native_fp4_chain import quick_ms


def fit_extra(weight, initial, train, quantized, count):
    n, k = weight.shape
    effective = unpack(initial["codes"], initial["blocks"], initial["scale"])
    weights = [(0.5 / len(x)) ** 0.5 for x in train]
    moments = lambda mats: sum(x.square().mean(0) * 0.5 for x in mats)
    impact = moments(quantized) * (weight.float() - effective).square().mean(0)
    impact += moments(
        [x.float() - q for x, q in zip(train, quantized, strict=True)]
    ) * weight.float().square().mean(0)
    groups = impact.view(-1, 16).sum(1).topk(count // 16).indices.sort().values.int()
    cols = (16 * groups[:, None] + torch.arange(16, device=weight.device)).flatten().long()

    def features(x, q):
        residual = (x[:, cols].float() - q[:, cols]).bfloat16().contiguous()
        return torch.cat((q[:, cols], quantized_inputs(residual)), 1)

    z = torch.cat([features(x, q) * t for x, q, t in zip(train, quantized, weights, strict=True)])
    y = torch.cat(
        [
            (x.float() @ weight.float().T - q @ effective.T) * t
            for x, q, t in zip(train, quantized, weights, strict=True)
        ]
    )
    # Ridge toward the exact column decomposition. Unseen directions retain
    # their BF16 weight rather than receiving an arbitrary fitted correction.
    prior = torch.cat(((weight.float() - effective)[:, cols], weight.float()[:, cols]), 1)
    norm = z.square().sum(0).sqrt().clamp_min(1e-5)
    zn = z / norm
    cov = zn.T @ zn
    cov.diagonal().add_(0.2)
    fit = (
        prior + (torch.cholesky_solve(zn.T @ (y - z @ prior.T), torch.linalg.cholesky(cov)) / norm[:, None]).T
    )
    alpha = initial["scale"]
    codes = initial["codes"].new_empty((n, fit.size(1) // 2))
    scales = codes.new_empty(n, fit.size(1) // 16)
    _fit[(triton.cdiv(scales.numel(), 32),)](
        fit.contiguous(), alpha, codes, scales, scales.numel(), 32, enable_fp_fusion=False
    )
    primary = from_blocked(initial["blocks"].view(torch.uint8), n, k // 16)
    packed = torch.cat((initial["codes"], codes), 1)
    blocks = to_blocked(torch.cat((primary, scales), 1).view(torch.float8_e4m3fn)).flatten()
    return groups, packed, blocks, alpha


@torch.inference_mode()
def study(run, candidate, development, library, layers):
    packages = {k: run / "packages" / v for k, v in (("base", "base"), ("candidate", candidate))}
    base, model = (load_worker(p, "rescols_" + k).model for k, p in packages.items())
    teacher = base.model.language_model
    target = model.model.language_model
    matmul = Matmul(library)
    data, records = collect_pairs(teacher, development, layers)
    results = {}
    for i in layers:
        weight = teacher.layers[i].mlp.down_proj.weight
        train = [product(data[b + "/fit"][i]) for b in ("flat", "agent")]
        quantized = [quantized_inputs(x) for x in train]
        stack = lambda mats: torch.cat([x.float() * (0.5 / len(x)) ** 0.5 for x in mats])
        initial = pack_correlated(weight, stack(train), stack(quantized), 0.03, False)
        plain = Down(matmul, initial["codes"], initial["blocks"], initial["scale"].item(), 16, 1)
        methods = {"fp8": target.layers[i].mlp.finish_pair, "fp4": plain}
        inputs = {}
        for count in (128, 256, 512):
            groups, packed, blocks, alpha = fit_extra(weight, initial, train, quantized, count)
            methods[str(count)] = projection(matmul, packed, blocks, alpha.item(), groups)
            src = data["flat/check"][i][:205]
            codes, scales = encode(src, groups)
            decoded = unpack(codes, scales.view(torch.float8_e4m3fn), alpha.new_tensor([1 / 16]))[: len(src)]
            x = product(src)
            q = quantized_inputs(x)
            cols = (groups[:, None] * 16 + torch.arange(16, device=src.device)).flatten().long()
            expected = torch.cat(
                (q, q[:, cols], quantized_inputs((x.float()[:, cols] - q[:, cols]).bfloat16().contiguous())),
                1,
            )
            rel = ((decoded - expected).norm() / expected.norm()).item()
            if not rel < 0.001:
                raise ValueError(f"packed calibration features disagree with hardware: {rel}")
            inputs[count] = dict(groups=groups.tolist(), encoder_relative_rms=rel)
        row = {}
        for name, call in methods.items():
            checks = {}
            for bank in ("flat", "agent"):
                src = data[bank + "/check"][i]
                truth = product(src).float() @ weight.float().T
                checks[bank] = ((call(src).float() - truth).norm() / truth.norm()).item()
            times = {}
            pool = data["agent/check"][i]
            for n in (320, 1024, 1208, 4096):
                pair = pool[torch.arange(n, device="cuda") % len(pool)]
                times[n] = quick_ms(lambda: call(pair))
            row[name] = dict(relative_output_rms=checks, ms=times)
            print(i, name, checks, times, flush=True)
        results[i] = dict(routes=row, fitted=inputs)
    return dict(
        packages={k: package_hashes(p) for k, p in packages.items()},
        library_sha256=digest(library),
        records=records,
        results=results,
        device=torch.cuda.get_device_name(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    for key in ("development", "library", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 9, 21])
    a = p.parse_args()
    a.output.write_text(
        json.dumps(study(a.run, a.candidate, a.development, a.library, a.layers), indent=2, allow_nan=False)
        + "\n"
    )
