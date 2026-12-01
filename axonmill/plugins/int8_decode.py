"""Build the small-batch CUDA integer projection for the target GPU ISA."""

import os
from pathlib import Path
import shutil
import subprocess

import torch


def apply(root, stage):
    source = Path(__file__).resolve().parents[1]
    sm = "sm_%d%d" % torch.cuda.get_device_capability()
    subprocess.run(
        [
            Path(os.environ["CUDA_HOME"]) / "bin/nvcc",
            "-O3",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-arch=" + sm,
            source / "compilers/int8_decode.cu",
            "-o",
            root / "libint8_decode.so",
        ],
        check=True,
    )
    shutil.copyfile(source / "runtime/int8_decode.py", root / "int8_decode.py")
    return [
        dict(
            module="int8_decode",
            sm=sm,
            include_head=stage.get("include_head", False),
            bits=stage.get("bits", 8),
            head_bits=stage.get("head_bits", stage.get("bits", 8)),
        )
    ]
