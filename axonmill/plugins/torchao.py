"""Build optional torchao weight-only packages in a short-lived compiler process."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


def apply(root, stage):
    subprocess.run(
        [sys.executable, "-m", __name__, str(root), json.dumps(stage)], check=True
    )
    return [
        dict(
            module="torchao_weights",
            **json.loads((root / "torchao/metadata.json").read_text()),
        )
    ]


def save_packed_linear(matrix, config, destination):
    import torch
    from torchao.quantization import quantize_

    rows, cols = matrix.shape
    layer = torch.nn.Linear(cols, rows, bias=False, device="meta", dtype=matrix.dtype)
    layer.weight = torch.nn.Parameter(matrix.to("cuda"), requires_grad=False)
    quantize_(layer, config)
    packed = layer.weight.detach()
    if type(packed) is torch.Tensor or tuple(packed.shape) != (rows, cols):
        raise ValueError(f"torchao did not preserve and pack the full projection: {destination}")
    torch.save(packed, destination)


def pack(root, stage):
    from importlib.metadata import version
    from safetensors import safe_open
    from safetensors.torch import save_file
    from torchao.quantization import (
        Int4WeightOnlyConfig,
        Int8WeightOnlyConfig,
    )

    bits = stage["bits"]
    if bits == 8:
        config = Int8WeightOnlyConfig(set_inductor_config=False)
    elif bits == 4:
        config = Int4WeightOnlyConfig(
            group_size=stage["group_size"], set_inductor_config=False
        )
    else:
        raise ValueError("torchao weight-only plugin supports four or eight bits")
    from .parameters import parameter_names

    active = parameter_names(root)
    select = re.compile(stage["selector"])
    packed = root / "torchao"
    packed.mkdir()
    modules = {}
    remaining = {}
    total = 0
    for path in sorted((root / "checkpoint").glob("*.safetensors")):
        keep = {}
        with safe_open(path, framework="pt", device="cpu") as src:
            meta = src.metadata() or {"format": "pt"}
            touched = False
            for key in src.keys():
                value = src.get_tensor(key)
                if key not in active or not select.fullmatch(key):
                    remaining[key] = path.name
                    total += value.nbytes
                    keep[key] = value
                    continue
                if not key.endswith(".weight") or value.ndim != 2:
                    raise ValueError(
                        f"selector includes an unsupported parameter: {key}"
                    )
                name = key.removesuffix(".weight")
                file = f"weight-{len(modules)}.pt"
                save_packed_linear(value, config, packed / file)
                modules[name] = file
                touched = True
            if touched and keep:
                save_file(keep, str(path.with_suffix(".new")), metadata=meta)
        if touched:
            if keep:
                path.with_suffix(".new").replace(path)
            else:
                path.unlink()
    if not modules:
        raise ValueError("no layers match the torchao selector")
    index = root / "checkpoint/model.safetensors.index.json"
    if index.is_file():
        from .weights import replace_json

        replace_json(index, dict(metadata={"total_size": total}, weight_map=remaining))
    info = dict(
        bits=bits,
        group_size=stage.get("group_size"),
        torchao_version=version("torchao"),
        modules=modules,
    )
    (packed / "metadata.json").write_text(json.dumps(info, indent=2))
    shutil.copyfile(
        Path(__file__).parents[1] / "runtime/torchao_weights.py",
        root / "torchao_weights.py",
    )


if __name__ == "__main__":
    pack(Path(sys.argv[1]), json.loads(sys.argv[2]))
