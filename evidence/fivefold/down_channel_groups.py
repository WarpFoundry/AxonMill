"""Group co-active SwiGLU channels offline and evaluate the native NVFP4 down projection."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from axonmill.package import package_hashes
from axonmill.runtime.blockscaled_matmul import Matmul
from axonmill.runtime.nvfp4_down import Down
from axonmill.source import digest

from .activation_fit import pack_correlated, quantized_inputs
from .exact_bank import load_worker
from .native_fp4_chain import quick_ms
from .prefill_rank import panel


def coactive(rows):
    # Match pairs of groups recursively. Standardize by channel energy so
    # a rare high-amplitude channel cannot dominate all later merges.
    profile = rows.abs().T.contiguous()
    members = torch.arange(profile.size(0), device=rows.device)[:, None]
    for _ in range(4):
        rms = profile.square().mean(1).sqrt().clamp_min(1e-12)
        unit = F.normalize(profile, dim=1)
        sim = (unit @ unit.T) - 0.07 * (rms.log()[:, None] - rms.log()).abs()
        sim.fill_diagonal_(-torch.inf)
        score = sim.cpu().numpy()
        remaining = np.arange(len(score))
        pairs = []
        while len(remaining):
            local = score[np.ix_(remaining, remaining)]
            nearest = np.argmax(local, axis=1)
            here = np.arange(len(remaining))
            a = here[(nearest[nearest] == here) & (here < nearest)]
            if not len(a):
                raise ValueError("channel matching did not converge")
            b = nearest[a]
            pairs.extend(zip(remaining[a], remaining[b]))
            keep = np.ones(len(remaining), dtype=bool)
            keep[a] = keep[b] = False
            remaining = remaining[keep]
        a, b = torch.tensor(pairs, device=rows.device).T
        profile = (profile[a] + profile[b]) * 0.5
        members = torch.cat((members[a], members[b]), dim=1)
    return members.flatten()


def product(pair):
    gate, up = pair.chunk(2, dim=-1)
    return F.silu(gate) * up


def collect_pairs(teacher, development, layers):
    receipts = {}
    data = {}
    for bank in ("flat", "agent"):
        path = development / f"{bank}.jsonl"
        for split, records in panel(path, 24, 12).items():
            key = bank + "/" + split
            data[key] = {i: [] for i in layers}

            def hook(i):
                def collect(layer, args):
                    hidden = args[0].flatten(0, -2)
                    ix = torch.linspace(
                        0, len(hidden) - 1, min(112, len(hidden)), device=hidden.device
                    ).long()
                    h = hidden[ix]
                    data[key][i].append(torch.cat((layer.gate_proj(h), layer.up_proj(h)), -1).cpu())

                return collect

            hooks = [teacher.layers[i].mlp.register_forward_pre_hook(hook(i)) for i in layers]
            try:
                for rec in records:
                    teacher(input_ids=torch.tensor([rec["input_ids"][:1536]], device="cuda"), use_cache=False)
            finally:
                for h in hooks:
                    h.remove()
            data[key] = {i: torch.cat(v).cuda() for i, v in data[key].items()}
            receipts[key] = dict(ids=[r["id"] for r in records], panel=digest(path))
    return data, receipts


@torch.inference_mode()
def study(run, candidate, development, library, layers):
    packages = {k: run / "packages" / v for k, v in (("base", "base"), ("candidate", candidate))}
    base, model = (load_worker(p, "groups_" + k).model for k, p in packages.items())
    teacher = base.model.language_model
    target = model.model.language_model
    matmul = Matmul(library)
    data, receipts = collect_pairs(teacher, development, layers)
    result = {}
    for i in layers:
        weight = teacher.layers[i].mlp.down_proj.weight
        fp8 = target.layers[i].mlp.finish_pair
        train = [product(data[bank + "/fit"][i]) for bank in ("flat", "agent")]
        width = train[0].size(1)
        balanced = torch.cat([x.float() * (0.5 / len(x)) ** 0.5 for x in train])
        orders = {
            "original": torch.arange(width, device="cuda"),
            "rms": balanced.square().sum(0).argsort(stable=True),
            "coactivation": coactive(balanced),
        }
        row = {}
        for name, order in orders.items():
            if not torch.equal(order.sort().values, orders["original"]):
                raise ValueError("invalid channel permutation")
            ordered = weight.index_select(1, order).contiguous()
            packed = pack_correlated(
                ordered,
                balanced[:, order].contiguous(),
                torch.cat(
                    [quantized_inputs(x[:, order].contiguous()) * (0.5 / len(x)) ** 0.5 for x in train]
                ),
                0.03,
                False,
            )
            project = Down(matmul, packed["codes"], packed["blocks"], packed["scale"].item(), 16, 1)
            pair_order = torch.cat((order, width + order))
            checks = {}
            for bank in ("flat", "agent"):
                src = data[bank + "/check"][i]
                permuted = src.index_select(1, pair_order)
                truth = product(src).float() @ weight.float().T
                actual = project(permuted).float()
                baseline = fp8(src).float()

                def err(v):
                    return ((v - truth).norm() / truth.norm()).item()

                checks[bank] = dict(
                    fp4=err(actual),
                    fp8=err(baseline),
                    permutation_only=err(product(permuted).float() @ ordered.float().T),
                )
                if checks[bank]["permutation_only"] > 1e-4:
                    raise ValueError("permutation changes the dense operator")
            timing = {}
            pool = data["agent/check"][i]
            for n in (320, 1024, 1208, 4096):
                pair = pool[torch.arange(n, device="cuda") % len(pool)]
                preordered = pair.index_select(1, pair_order)
                # Fused gate/up weights would emit this order directly. Record
                # explicit reordering separately for producers without that option.
                timing[n] = dict(
                    fp8=quick_ms(lambda: fp8(pair)),
                    fp4_preordered=quick_ms(lambda: project(preordered)),
                    fp4_gather=quick_ms(lambda: project(pair.index_select(1, pair_order))),
                )
            row[name] = dict(
                checks=checks,
                timing_ms=timing,
                order_sha256=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest(),
            )
            print(i, name, checks, timing[1208], flush=True)
        result[i] = row
    return dict(
        packages={k: package_hashes(p) for k, p in packages.items()},
        library_sha256=digest(library),
        records=receipts,
        results=result,
        device=torch.cuda.get_device_name(),
        max_sampled_rows=112,
        max_prefix=1536,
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
