"""Pack shared-input FP8 projections from the original weight shards for prefill."""

from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def apply(root, stage):
    shards = {}
    for p in sorted((root / "checkpoint").glob("*.safetensors")):
        with safe_open(p, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.startswith(stage["prefix"]):
                    shards[key] = p
    groups, packed = {}, {}
    for key in shards:
        if key.endswith(".self_attn.q_proj.weight"):
            names = ("q_proj", "k_proj", "v_proj")
        elif key.endswith(".linear_attn.in_proj_qkv.weight"):
            names = ("in_proj_qkv", "in_proj_z")
        else:
            continue
        parent = key.removesuffix("." + names[0] + ".weight")
        matrices = []
        for name in names:
            field = f"{parent}.{name}.weight"
            with safe_open(shards[field], framework="pt", device="cpu") as reader:
                matrices.append(reader.get_tensor(field))
        if any(w.dtype != torch.bfloat16 or w.ndim != 2 or w.size(1) != matrices[0].size(1)
               for w in matrices):
            raise ValueError(f"incompatible shared-input FP8 geometry in {parent}")
        weight = torch.cat(matrices).float()
        scale = weight.abs().amax().clamp_min(1e-12) / 448
        packed[parent + ".codes"] = (weight / scale).clamp(-448,448).to(torch.float8_e4m3fn)
        packed[parent + ".scale"] = scale.reshape(1)
        groups[parent] = list(names)
    if not groups:
        raise ValueError("no compatible attention input groups")
    save_file(packed, str(root / "joint_prefill.safetensors"))
    shutil.copyfile(Path(__file__).parents[1] / "runtime/joint_prefill.py", root / "joint_prefill.py")
    return [dict(module="joint_prefill", groups=groups)]
