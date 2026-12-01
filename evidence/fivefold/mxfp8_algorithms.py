"""Measure cuBLASLt heuristic choices for the actual SM120 prefill projection shapes."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess

import torch
from nvidia import cublas
from axonmill.runtime.blockscaled_matmul import Matmul
from .prefill_products import milliseconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    include = next(Path(p) for p in cublas.__path__ if (Path(p) / "include/cublasLt.h").exists())
    cuda = Path(os.environ["CUDA_HOME"])
    headers = next(p for p in [cuda / "include", *cuda.glob("targets/*/include")] if (p / "cuda_runtime.h").exists())
    so = args.output / "algorithms.so"
    subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", "-shared", "-I" + str(include / "include"),
                    "-I" + str(headers), str(Path(__file__).with_suffix(".cpp")),
                    str(include / "lib/libcublasLt.so.12"), "-o", str(so)], check=True)
    matmul = Matmul(so)
    matmul.lib.choose_algorithm.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.POINTER(C.c_int)]
    results = {}
    generator = torch.Generator(device="cuda").manual_seed(128)
    for rows in (320, 1024, 1216, 4096):
        for n, k in ((7168, 1024), (1024, 3584), (6144, 1024), (1024, 2048)):
            raw = lambda shape: torch.randn(shape, device="cuda", generator=generator).to(torch.float8_e4m3fn)
            x, w = raw((rows, k)), raw((n, k))
            scales = torch.full((max(rows, n) * k // 32 + 4096,), 127, device="cuda", dtype=torch.uint8)
            out = torch.empty(rows, n, device="cuda", dtype=torch.bfloat16)
            def project():
                matmul.project(x, w, scales, scales, 0.25, k, out)
            project()
            reference = out.clone()
            count = C.c_int()
            shape = rows, n, k
            plan = matmul.plans[shape]
            variants = []
            for ordinal in range(32):
                rc = matmul.lib.choose_algorithm(matmul.handle, plan, ordinal, C.byref(count))
                if ordinal >= count.value:
                    break
                if rc:
                    continue
                project()
                delta = (out.float() - reference.float()).abs()
                if not torch.isfinite(delta).all():
                    continue
                variants.append(dict(ordinal=ordinal, ms=milliseconds(project),
                                     max_abs=delta.max().item(), identical=not bool(delta.any())))
            results[str(shape)] = variants
            print(shape, len(variants), min(variants,key=lambda v:v['ms']), flush=True)
    (args.output / "results.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name(),
                  torch=torch.__version__, seed=128, shapes=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
