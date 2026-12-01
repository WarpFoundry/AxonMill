"""Ahead-of-time compile a typed Triton SwiGLU kernel into a device-specific cubin."""

import json
from pathlib import Path
import sys
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def swiglu(a, b, c, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + i, i < n, 0).to(tl.float32)
    y = tl.load(b + i, i < n, 0).to(tl.float32)
    s = (x / (1.0 + tl.exp(-x))).to(tl.bfloat16).to(tl.float32)
    tl.store(c + i, s * y, i < n)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    block = int(sys.argv[3])
    src = ASTSource(
        swiglu,
        signature={
            "a": "*bf16",
            "b": "*bf16",
            "c": "*bf16",
            "n": "i32",
            "BLOCK": "constexpr",
        },
        constexprs={"BLOCK": block},
    )
    binary = triton.compile(
        src,
        target=GPUTarget("cuda", int(sys.argv[2].split("_")[1]), 32),
        options={"num_warps": 4, "enable_fp_fusion": False},
    )
    if binary.metadata.global_scratch_size:
        raise ValueError("SwiGLU unexpectedly requires a global scratch allocator")
    (dest / "swiglu.cubin").write_bytes(binary.asm["cubin"])
    (dest / "op.json").write_text(
        json.dumps(
            dict(
                symbol=binary.name,
                threads=128,
                block=block,
                shared=binary.metadata.shared,
                args=["a", "b", "c", "n"],
                compiler="triton",
                version=triton.__version__,
            )
        )
    )
