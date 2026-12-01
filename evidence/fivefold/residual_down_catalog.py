"""Fit selected single-GEMM SwiGLU corrections and extend an existing optimized catalog."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from axonmill.source import digest

from .activation_fit import pack_correlated, quantized_inputs
from .down_channel_groups import collect_pairs, product
from .down_residual_columns import fit_extra
from .exact_bank import load_worker


@torch.inference_mode()
def build(run, candidate, development, ranking, catalog, parent, out, counts, extra):
    base = load_worker(run / "packages/base", "down_fit").model.model.language_model
    package = run / "packages" / candidate
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    ranked = json.loads(ranking.read_text())["ranked"]
    names = [name for name in ranked if name != f"model.language_model.layers.{len(base.layers) - 1}.mlp"]
    if len(set(names)) != len(names) or min(counts) < 1 or max(counts) > len(names):
        raise ValueError("invalid layer selection")
    names = names[: max(counts)]
    layers = [int(n.split(".")[-2]) for n in names]
    data, records = collect_pairs(base, development, layers)
    tensors = {}
    for name, i in zip(names, layers, strict=True):
        train = [product(data[b + "/fit"][i]) for b in ("flat", "agent")]
        weight = base.layers[i].mlp.down_proj.weight
        q = [quantized_inputs(x) for x in train]

        def stack(mats):
            return torch.cat([x.float() * (0.5 / len(x)) ** 0.5 for x in mats])

        initial = pack_correlated(weight, stack(train), stack(q), 0.03, False)
        groups, codes, blocks, scale = fit_extra(weight, initial, train, q, extra)
        tensors.update(
            {
                name + "." + k: v.cpu()
                for k, v in dict(groups=groups, codes=codes, blocks=blocks, scale=scale).items()
            }
        )
    metadata = dict(source=digest(package / "source.json"), fp8=digest(package / "fp8.safetensors"))
    spec = json.loads(catalog.read_text())
    for n in counts:
        strategy = f"{parent}-down{n}x{extra}"
        path = out / f"down{n}x{extra}.safetensors"
        save_file(
            {k: v for k, v in tensors.items() if k.rsplit(".", 1)[0] in names[:n]}, path, metadata=metadata
        )
        spec["operators"][strategy] = dict(
            plugin="residual_columns",
            names=names[:n],
            minimum_rows=64,
            calibration="${AXONMILL_DOWN_COLUMNS}/" + path.name,
            sha256=digest(path),
        )
        spec["requirements"][strategy] = dict(compute_major=[12], gate_dtype="BF16")
        spec["strategies"][strategy] = [*spec["strategies"][parent], strategy]
    (out / "catalog.json").write_text(json.dumps(spec, indent=2) + "\n")
    return dict(
        records=records,
        source=metadata,
        ranking=digest(ranking),
        names=names,
        counts=counts,
        extra=extra,
        factors={p.name: digest(p) for p in sorted(out.glob("*.safetensors"))},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    for key in ("development", "ranking", "catalog", "output", "receipt"):
        p.add_argument(key, type=Path)
    p.add_argument("--parent", required=True)
    p.add_argument("--counts", type=int, nargs="+", default=[3, 6])
    p.add_argument("--extra", type=int, default=256)
    a = p.parse_args()
    a.receipt.write_text(
        json.dumps(
            build(
                a.run, a.candidate, a.development, a.ranking, a.catalog, a.parent, a.output, a.counts, a.extra
            ),
            indent=2,
        )
        + "\n"
    )
