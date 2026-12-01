"""Pack NVFP4 prefill overlays from the effective matrices of a sealed FP8 stage."""

from importlib.metadata import version
import os
from pathlib import Path
import shutil
import subprocess

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from ..runtime.nvfp4 import NVFP4Linear, pack


def build_library(root):
    from nvidia import cublas

    package = next(
        Path(directory) for directory in cublas.__path__
        if (Path(directory) / "include/cublasLt.h").is_file()
    )
    library = package / "lib/libcublasLt.so.12"
    cuda = Path(os.environ["CUDA_HOME"])
    headers = next(
        path for path in (cuda / "include", *sorted(cuda.glob("targets/*/include")))
        if (path / "cuda_runtime.h").is_file()
    )
    source = Path(__file__).resolve().parents[1]
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC",
         "-I" + str(package / "include"), "-I" + str(headers),
         str(source / "compilers/nvfp4_matmul.cpp"), str(library),
         "-o", str(root / "libnvfp4_matmul.so")],
        check=True,
    )


def apply(root, stage):
    build_library(root)
    candidates = []
    limit = stage.get("max_layers")
    if limit is not None and limit < 1:
        raise ValueError("max_layers must be positive")
    with safe_open(root / "fp8.safetensors", framework="pt") as fp8:
        for key in fp8.keys():
            if not key.endswith(".mlp.gate_proj.weight.codes"):
                continue
            parent = key.removesuffix(".gate_proj.weight.codes")
            parts = []
            for side in ("gate_proj", "up_proj"):
                base = f"{parent}.{side}.weight"
                w = fp8.get_tensor(base + ".codes").float() * fp8.get_tensor(base + ".scale")
                parts.append(w.bfloat16())
            name = parent + ".gate_up"
            weight = torch.cat(parts)
            tensors = pack(weight)
            error = 0.0
            if limit is not None:
                # Compare against the actual FP8 matrix the overlay replaces.
                layer = NVFP4Linear(**{k: v.cuda() for k, v in tensors.items()}, cache_decode=True)
                reference = weight.cuda().float()
                error = ((layer.decode_weight.float() - reference).norm() / reference.norm().clamp_min(1e-12)).item()
                del layer, reference
            candidates.append((error, name, tensors))
    if not candidates:
        raise ValueError("NVFP4 overlay requires packed FP8 gate and up projections")
    chosen = sorted(candidates, key=lambda item: (item[0], item[1]))[:limit]
    names = [name for _, name, _ in chosen]
    packed = {name + "." + key: value for _, name, tensors in chosen for key, value in tensors.items()}
    save_file(packed, str(root / "nvfp4_overlay.safetensors"))
    shutil.copyfile(Path(__file__).resolve().parents[1] / "runtime/nvfp4_overlay.py", root / "nvfp4_overlay.py")
    binding = dict(
        module="nvfp4_overlay",
        names=names,
        minimum_rows=stage["minimum_rows"],
        sm=list(torch.cuda.get_device_capability()),
        torchao=version("torchao"),
    )
    if limit is not None:
        binding["selection"] = dict(
            metric="relative_weight_l2",
            max_layers=limit,
            scores={name: error for error, name, _ in candidates},
        )
    return [binding]
