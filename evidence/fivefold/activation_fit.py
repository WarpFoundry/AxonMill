"""Fit native FP4 blocks against calibrated down-projection inputs and check unseen episodes."""

import argparse
import json
from pathlib import Path

import torch
import triton
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4
from torchao.prototype.mx_formats.utils import to_blocked
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor, unpack_uint4, f4_unpacked_to_f32

from axonmill.compilers.nvfp4_scales import _fit, pack_fitted
from axonmill.runtime.model import load_class
from axonmill.source import digest
from .prefill_rank import panel


def unpack(codes, scales, alpha):
    tensor = NVFP4Tensor(codes, scales.flatten(), 16, torch.bfloat16, alpha, None, is_swizzled_scales=True)
    return tensor.to_dtype(torch.float32)


def quantized_inputs(x):
    # The deployed SwiGLU encoder quantizes the BF16 product with a gain of 16.
    scales, codes = triton_quantize_nvfp4(x * 16)
    return unpack(codes, scales, x.new_tensor([1 / 16], dtype=torch.float32))


def pack_correlated(weight, activation, quantized, damp, compensate):
    cov = quantized.T @ quantized
    cov.diagonal().add_(damp * cov.diagonal().mean())
    chol = torch.linalg.cholesky(cov)
    work = weight.float().clone()
    if compensate:
        discrepancy = (activation - quantized) @ work.T
        work.add_(torch.cholesky_solve(quantized.T @ discrepancy, chol).T)
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(chol), upper=True)
    alpha = (weight.abs().amax().float() / (6 * 448)).clamp_min(1e-12).reshape(1)
    channels, width = work.shape
    codes = torch.empty((channels, 8), device=work.device, dtype=torch.uint8)
    scales = torch.empty(channels, device=work.device, dtype=torch.uint8)
    packed = codes.new_empty(channels, width // 2)
    factors = scales.new_empty(channels, width // 16)
    for start in range(0, width, 16):
        stop = start + 16
        block = work[:, start:stop].contiguous()
        _fit[(triton.cdiv(channels, 32),)](block, alpha, codes, scales, channels, 32, enable_fp_fusion=False)
        effective = f4_unpacked_to_f32(unpack_uint4(codes)) * (scales.view(torch.float8_e4m3fn).float() * alpha)[:, None]
        packed[:, start // 2:stop // 2] = codes
        factors[:, start // 16] = scales
        if stop < width:
            errors = torch.linalg.solve_triangular(hinv[start:stop, start:stop].T,
                                                   (block - effective).T.contiguous(), upper=False).T
            work[:, stop:].addmm_(errors, hinv[start:stop, stop:], alpha=-1.)
    return dict(codes=packed, blocks=to_blocked(factors.view(torch.float8_e4m3fn)).flatten(), scale=alpha)


def fit(weight, activation, quantized, damp, compensate):
    packed = pack_correlated(weight, activation, quantized, damp, compensate)
    return unpack(packed["codes"], packed["blocks"], packed["scale"])


@torch.inference_mode()
def study(package, panels, layers, fit_count, check_count):
    source = json.loads((package / "source.json").read_text())
    model = load_class(package, source).from_pretrained(package / "checkpoint", dtype="auto",
                                                        local_files_only=True).eval().to("cuda")
    body = model.model.language_model
    samples, identities, panel_hashes = {}, {}, {}
    for bank in ("flat", "agent"):
        path = panels / f"search-{bank}.jsonl"
        panel_hashes[bank] = digest(path)
        for name, records in panel(path, fit_count, check_count).items():
            key = f"{bank}/{name}"
            identities[key] = [r["id"] for r in records]
            data = {i: [] for i in layers}
            def collector(i):
                def save(module, args):
                    rows = args[0].view(-1, args[0].size(-1))
                    indices = torch.linspace(0, len(rows) - 1, min(len(rows), 256), device=rows.device).long()
                    data[i].append(rows.index_select(0, indices))
                return save
            handles = [body.layers[i].mlp.down_proj.register_forward_pre_hook(collector(i)) for i in layers]
            try:
                for record in records:
                    ids = torch.tensor([record["input_ids"][:1536]], device="cuda")
                    body(input_ids=ids, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
            samples[key] = {i: torch.cat(v) for i, v in data.items()}
    results = {}
    for i in layers:
        weight = body.layers[i].mlp.down_proj.weight
        train = [samples[f"{bank}/fit"][i] for bank in ("flat", "agent")]
        x = torch.cat([v.float() * (0.5 / len(v)) ** 0.5 for v in train])
        x4 = torch.cat([quantized_inputs(v) * (0.5 / len(v)) ** 0.5 for v in train])
        packed = pack_fitted(weight)
        weights = {"independent-block-scales": unpack(packed["codes"].cuda(), packed["blocks"].cuda(),
                                                       packed["scale"].cuda())}
        for compensate in (False, True):
            label = "correlated-blocks" + ("-and-input-correction" if compensate else "")
            weights[label] = fit(weight, x, x4, .03, compensate)
        errors = {}
        for bank in ("flat", "agent"):
            h = samples[f"{bank}/check"][i]
            target = h.float() @ weight.float().T
            encoded = quantized_inputs(h)
            errors[bank] = {name: ((encoded @ value.T - target).norm() / target.norm()).item()
                            for name, value in weights.items()}
        results[i] = errors
        print(i, errors, flush=True)
    return dict(source=source, device=torch.cuda.get_device_name(), panel_sha256=panel_hashes, records=identities,
                sampled_tokens={k: len(v[layers[0]]) for k, v in samples.items()}, damp=.03,
                activation_gain=16, max_prefix=1536, max_rows_per_episode=256,
                measure="unseen down-projection RMS error against BF16 input and weight", results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("package", "panels", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 9, 21])
    parser.add_argument("--fit", type=int, default=12)
    parser.add_argument("--check", type=int, default=6)
    args = parser.parse_args()
    args.output.write_text(json.dumps(study(args.package, args.panels, args.layers, args.fit, args.check),
                                      indent=2) + "\n")
