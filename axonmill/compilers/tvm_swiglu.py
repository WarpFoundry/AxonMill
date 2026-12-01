"""Compile an elementwise BF16 SwiGLU kernel using TVM TensorIR on CUDA."""

import json
from pathlib import Path
import re
import sys
import tvm
from tvm.script import tirx as T


@T.prim_func
def swiglu(a: T.handle, b: T.handle, c: T.handle, n: T.int32):
    A = T.match_buffer(a, (n,), "bfloat16")
    B = T.match_buffer(b, (n,), "bfloat16")
    C = T.match_buffer(c, (n,), "bfloat16")
    for bx in T.thread_binding(T.ceildiv(n, 256), thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            i = bx * 256 + tx
            if i < n:
                x = T.Cast("float32", A[i])
                activated = T.Cast("bfloat16", x / (T.float32(1) + T.exp(-x)))
                C[i] = T.Cast(
                    "bfloat16", T.Cast("float32", activated) * T.Cast("float32", B[i])
                )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    import tvm_ffi
    import subprocess

    @tvm_ffi.register_global_func("tvm_callback_cuda_compile", override=True)
    def compile_cuda(code, *args):
        source = directory / "swiglu.cu"
        source.write_text(code)
        dest = directory / "swiglu.cubin"
        subprocess.run(
            [
                "nvcc",
                "--cubin",
                "-arch=" + sys.argv[2],
                "--fmad=false",
                "-o",
                str(dest),
                str(source),
            ],
            check=True,
        )
        return bytearray(dest.read_bytes())

    tvm.tirx.build(
        swiglu, target=tvm.target.Target({"kind": "cuda", "arch": sys.argv[2]})
    )
    code = (directory / "swiglu.cu").read_text()
    signature = re.search(r"__launch_bounds__\(256\)\s+(\w+)\(([^)]*)\)", code)
    if not signature:
        signature = re.search(r"void\s+(\w+)\(([^)]*A_ptr[^)]*)\)\s*\{", code)
    if not signature or [s.strip().split()[-1] for s in signature[2].split(",")] != [
        "A_ptr",
        "B_ptr",
        "C_ptr",
        "n",
    ]:
        raise ValueError("unsupported TVM CUDA kernel signature")
    (directory / "op.json").write_text(
        json.dumps(
            dict(
                symbol=signature[1],
                threads=256,
                block=256,
                shared=0,
                args=["a", "b", "c", "n"],
                compiler="tvm",
                version=tvm.__version__,
            )
        )
    )
