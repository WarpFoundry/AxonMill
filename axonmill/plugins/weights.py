"""Streaming safetensors rewrites for deployable compression candidates."""

import json
from pathlib import Path
import shutil
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .parameters import parameter_names


def replace_json(path, data):
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def apply(root, stage):
    folder = root / "checkpoint"
    shards = sorted(folder.glob("*.safetensors"))
    index = folder / "model.safetensors.index.json"
    keys = {}
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as shard:
            keys.update({key: path for key in shard.keys()})

    def read(key):
        with safe_open(keys[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key)

    mode = stage["mode"]
    prefix = stage.get("prefix", "")
    active = keys.keys() & parameter_names(root)
    projections = sorted(
        k
        for k in active
        if k.startswith(prefix) and k.endswith(".mlp.gate_proj.weight")
    )
    if mode in ("prune", "int8") and not projections:
        raise ValueError("no compatible gated feed-forward projections")
    rules = {}
    if mode == "prune":
        config = json.loads((folder / "config.json").read_text())
        text = config.get("text_config", config)
        width = text["intermediate_size"]
        keep = width - int(stage["remove_channels"])
        if not 0 < keep < width:
            raise ValueError("invalid structured pruning width")
        for gate in projections:
            up = gate.replace(".gate_proj.", ".up_proj.")
            down = gate.replace(".gate_proj.", ".down_proj.")
            if read(gate).shape[0] != width:
                raise ValueError(
                    "heterogeneous MLP widths require a different transform"
                )
            importance = (
                read(gate).float().square().mean(1)
                * read(up).float().square().mean(1)
                * read(down).float().square().mean(0)
            )
            indices = importance.topk(keep).indices.sort().values
            for key, axis in [(gate, 0), (up, 0), (down, 1)]:
                rules[key] = (axis, indices)
        text["intermediate_size"] = keep
        replace_json(folder / "config.json", config)
    elif mode in ("int8", "fp8", "nvfp4"):
        if mode in ("fp8", "nvfp4"):
            suffixes = stage.get(
                "suffixes",
                [
                    ".mlp.gate_proj.weight",
                    ".mlp.up_proj.weight",
                    ".mlp.down_proj.weight",
                ],
            )
            projections = [
                k
                for k in active
                if k.startswith(prefix) and any(k.endswith(s) for s in suffixes)
            ]
        if not projections:
            raise ValueError("no matching quantization targets")
        rules = {k: None for k in projections}
    else:
        raise ValueError(f"unknown weight transform {mode}")
    shared_scales = {}
    if mode == "fp8" and stage.get("fuse_gate_up"):
        for gate in rules:
            if not gate.endswith(".mlp.gate_proj.weight"):
                continue
            up = gate.removesuffix("gate_proj.weight") + "up_proj.weight"
            if up not in rules or read(up).shape != read(gate).shape:
                raise ValueError("packed FP8 requires matching selected gate and up projections")
            peak = torch.maximum(read(gate).abs().amax(), read(up).abs().amax())
            shared_scales[gate] = shared_scales[up] = peak.float().clamp_min(1e-12) / 448
        if not shared_scales:
            raise ValueError("packed FP8 requires at least one gate and up projection pair")
    packed = {}
    new_index = {}
    total = 0
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as src:
            tensors = {}
            metadata = src.metadata() or {"format": "pt"}
            for key in src.keys():
                value = src.get_tensor(key)
                if key in rules:
                    if mode == "nvfp4":
                        from ..runtime.nvfp4 import pack

                        packed.update(
                            {
                                key + "." + field: tensor
                                for field, tensor in pack(value).items()
                            }
                        )
                        continue
                    if mode == "fp8":
                        scale = shared_scales.get(key)
                        if scale is None:
                            scale = value.float().abs().amax().clamp_min(1e-12) / 448
                        packed[key + ".scale"] = scale.reshape(1).clone()
                        packed[key + ".codes"] = (
                            (value.float() / scale)
                            .clamp(-448, 448)
                            .to(torch.float8_e4m3fn)
                        )
                        continue
                    if mode == "int8":
                        scale = value.float().abs().amax(dim=1).clamp_min(1e-12) / 127
                        packed[key + ".scale"] = scale
                        packed[key + ".codes"] = (
                            (value.float() / scale[:, None])
                            .round()
                            .clamp(-127, 127)
                            .to(torch.int8)
                        )
                        continue
                    axis, rows = rules[key]
                    value = value.index_select(axis, rows)
                tensors[key] = value
                total += value.nbytes
                new_index[key] = path.name
            tmp = path.with_suffix(".new")
            if tensors:
                save_file(tensors, str(tmp), metadata=metadata)
        if tensors:
            tmp.replace(path)
        else:
            path.unlink()
    if index.is_file():
        replace_json(index, dict(metadata={"total_size": total}, weight_map=new_index))
    if packed:
        save_file(packed, str(root / (mode + ".safetensors")))
        shutil.copyfile(
            Path(__file__).parents[1] / "runtime" / (mode + ".py"),
            root / (mode + ".py"),
        )
        if mode == "nvfp4":
            from importlib.metadata import version

            binding = dict(module=mode, names=sorted(rules), torchao=version("torchao"))
            if stage.get("decode") == "bf16-cache":
                binding["decode"] = stage["decode"]
            return [binding]
        binding = dict(module=mode, names=sorted(rules), decode=stage.get("decode", "gemv"))
        if shared_scales:
            binding["fuse_gate_up"] = True
            if stage.get("fuse_swiglu_encode"):
                binding["fuse_swiglu_encode"] = True
                if stage.get("tune_tiles"):
                    binding["tune_tiles"] = True
        return [binding]
    return []
