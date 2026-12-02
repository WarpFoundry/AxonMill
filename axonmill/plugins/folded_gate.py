"""Append quantized latent correction channels to a calibrated prefill strategy."""

import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..compilers.folded_gate import tail
from ..source import digest


def apply(root, stage):
    if not (root / "hardware_fp4_pack.py").is_file():
        raise ValueError("expected the measured hardware-adaptive FP4 parent")
    tensors = {}
    for filename, expected in stage["parents"].items():
        if (
            filename not in ("svd_gate.safetensors", "svd_gdn_pair.safetensors")
            or digest(root / filename) != expected
        ):
            raise ValueError("folded stage requires its measured projection factors")
        with safe_open(root / filename, framework="pt", device="cuda") as reader:
            for key in reader.keys():
                if not key.endswith(".up"):
                    continue
                name = key.removesuffix(".up")
                n, k = reader.get_slice(name + ".codes").get_shape()
                if f"{n}x{2 * k}" not in stage["routes"]:
                    continue
                factor, hi, a, lo, b = tail(reader.get_tensor(key), 16)
                tensors[name + ".codes"] = torch.cat((hi, hi, lo, lo), 1).cpu()
                tensors[name + ".blocks"] = torch.cat((a, a, b, b), 1).cpu()
                tensors[name + ".factor"] = torch.tensor([factor], dtype=torch.float32)
    if not tensors:
        raise ValueError("the measured routes selected no projection")
    save_file(tensors, root / "folded_gate.safetensors")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/folded_gate.py", root / "folded_gate.py")
    return [dict(module="folded_gate", routes=stage["routes"])]
