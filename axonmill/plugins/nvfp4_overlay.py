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
from ..source import digest


def build_library(root, *, mxfp8=False):
    import nvidia

    major = torch.version.cuda.split(".")[0]
    folder = "cublas" if major == "12" else f"cu{major}"
    soname = f"libcublasLt.so.{major}"
    for directory in nvidia.__path__:
        package = Path(directory) / folder
        library = package / "lib" / soname
        if library.is_file() and (package / "include/cublasLt.h").is_file():
            break
    else:
        raise RuntimeError(f"missing {soname} and matching headers in the NVIDIA packages")
    cuda = Path(os.environ["CUDA_HOME"])
    headers = next(
        path for path in (cuda / "include", *sorted(cuda.glob("targets/*/include")))
        if (path / "cuda_runtime.h").is_file()
    )
    source = Path(__file__).resolve().parents[1]
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC",
         "-I" + str(package / "include"), "-I" + str(headers),
         *(["-DAXONMILL_MXFP8"] if mxfp8 else []),
         str(source / "compilers/nvfp4_matmul.cpp"), str(library),
         "-o", str(root / ("libmxfp8_matmul.so" if mxfp8 else "libnvfp4_matmul.so"))],
        check=True,
    )


def apply(root, stage):
    requested = stage.get("names")
    if requested is not None:
        if not requested or len(set(requested)) != len(requested) or stage.get("max_layers") is not None:
            raise ValueError("expected a unique, nonempty calibrated projection list")
        if digest(root / "fp8.safetensors") != stage["fp8_sha256"]:
            raise ValueError("the calibrated overlay belongs to different FP8 weights")
    build_library(root)
    rotation = stage.get("rotation_seed")
    candidates = []
    limit = stage.get("max_layers")
    if limit is not None and limit < 1:
        raise ValueError("max_layers must be positive")
    with safe_open(root / "fp8.safetensors", framework="pt") as fp8:
        for key in fp8.keys():
            if not key.endswith(".mlp.gate_proj.weight.codes"):
                continue
            parent = key.removesuffix(".gate_proj.weight.codes")
            name = parent + ".gate_up"
            if requested is not None and name not in requested:
                continue
            parts = []
            for side in ("gate_proj", "up_proj"):
                base = f"{parent}.{side}.weight"
                w = fp8.get_tensor(base + ".codes").float() * fp8.get_tensor(base + ".scale")
                parts.append(w.bfloat16())
            weight = torch.cat(parts)
            if rotation is not None:
                from ..runtime.block_rotation import rotate

                rng = torch.Generator().manual_seed(rotation)
                signs = torch.randint(0, 2, (weight.size(-1),), generator=rng, dtype=torch.int8) * 2 - 1
                weight = rotate(weight.cuda(), signs.cuda())
            tensors = pack(weight)
            if rotation is not None:
                tensors["signs"] = signs
            error = 0.0
            if limit is not None:
                # Compare against the actual FP8 matrix the overlay replaces.
                layer = NVFP4Linear(**{k: tensors[k].cuda() for k in ("codes", "blocks", "scale")}, cache_decode=True)
                reference = weight.cuda().float()
                error = ((layer.decode_weight.float() - reference).norm() / reference.norm().clamp_min(1e-12)).item()
                del layer, reference
            candidates.append((error, name, tensors))
    if not candidates:
        raise ValueError("NVFP4 overlay requires packed FP8 gate and up projections")
    chosen = sorted(candidates, key=lambda item: (item[0], item[1]))[:limit]
    names = [name for _, name, _ in chosen]
    if requested is not None and set(names) != set(requested):
        raise ValueError("calibrated projections are missing from the FP8 package")
    packed = {name + "." + key: value for _, name, tensors in chosen for key, value in tensors.items()}
    save_file(packed, str(root / "nvfp4_overlay.safetensors"))
    shutil.copyfile(Path(__file__).resolve().parents[1] / "runtime/nvfp4_overlay.py", root / "nvfp4_overlay.py")
    shutil.copyfile(Path(__file__).resolve().parents[1] / "runtime/blockscaled_matmul.py", root / "blockscaled_matmul.py")
    binding = dict(
        module="nvfp4_overlay",
        names=names,
        minimum_rows=stage["minimum_rows"],
        sm=list(torch.cuda.get_device_capability()),
        torchao=version("torchao"),
    )
    if rotation is not None:
        source = Path(__file__).resolve().parents[1] / "runtime/block_rotation.py"
        shutil.copyfile(source, root / "block_rotation.py")
        binding["rotation_seed"] = rotation
    if limit is not None:
        binding["selection"] = dict(
            metric="relative_weight_l2",
            max_layers=limit,
            scores={name: error for error, name, _ in candidates},
        )
    return [binding]
