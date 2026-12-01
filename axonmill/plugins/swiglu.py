"""Ahead-of-time compilation of a gated activation for a specific CUDA target."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parents[1]


def apply(root, stage):
    compiler = stage["compiler"]
    if compiler not in ("tvm", "triton"):
        raise ValueError("unsupported compiler")
    import torch

    sm = "sm_%d%d" % torch.cuda.get_device_capability()
    toolkit = Path(os.environ["CUDA_HOME"])
    env = dict(os.environ, PATH=str(toolkit / "bin") + ":" + os.environ["PATH"])
    python = os.environ["AXONMILL_" + compiler.upper() + "_PYTHON"]
    op = root / "operators"
    op.mkdir()
    with TemporaryDirectory() as temp:
        build = Path(temp)
        subprocess.run(
            [
                python,
                HERE / "compilers" / (compiler + "_swiglu.py"),
                build,
                sm,
                str(stage.get("block", 256)),
            ],
            check=True,
            env=env,
        )
        for name in ["op.json", "swiglu.cubin"]:
            shutil.copyfile(build / name, op / name)
    subprocess.run(
        [
            "c++",
            "-O3",
            "-shared",
            "-fPIC",
            str(HERE / "compilers/launch.cpp"),
            "-I" + str(toolkit / "targets/x86_64-linux/include"),
            "-L" + str(toolkit / "targets/x86_64-linux/lib/stubs"),
            "-lcuda",
            "-o",
            op / "launch.so",
        ],
        check=True,
    )
    shutil.copyfile(HERE / "runtime/swiglu.py", root / "swiglu.py")
    return [dict(module="swiglu", sm=sm, compiler=compiler)]
