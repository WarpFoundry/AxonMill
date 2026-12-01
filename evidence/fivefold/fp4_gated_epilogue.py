"""Apply a rank-corrected FP4 gate/up GEMM and emit packed SwiGLU output in one kernel."""

import argparse
import ctypes as C
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from flashinfer.gemm.gemm_svdquant import mm_nvfp4_svdquant

from axonmill.package import package_hashes
from axonmill.runtime.fp8 import _swiglu_encode
from axonmill.source import digest

from .exact_bank import load_worker


@triton.jit
def _offset(rows, groups, K: tl.constexpr):
    return (
        (rows[:, None] // 128 * (K // 64) + groups[None, :] // 4) * 512
        + rows[:, None] % 32 * 16
        + rows[:, None] % 128 // 32 * 4
        + groups[None, :] % 4
    )


@triton.jit
def _fused(
    A,
    ScaleA,
    W,
    ScaleW,
    Down,
    Up,
    Alpha,
    Out,
    M,
    K: tl.constexpr,
    Mid: tl.constexpr,
    Rank: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    kb = tl.arange(0, BK // 2)
    ks = tl.arange(0, BK // 16)
    acc = tl.full((BM, BN), 0, tl.float32)
    for t in range(K // BK):
        inner = t * (BK // 2) + kb
        block = t * (BK // 16) + ks
        a = tl.load(A + row[:, None] * (K // 2) + inner[None, :], row[:, None] < M, 0)
        w = tl.load(W + col[:, None] * (K // 2) + inner[None, :])
        sa = tl.load(ScaleA + _offset(row, block, K)).to(tl.float8e4nv, bitcast=True)
        sw = tl.load(ScaleW + col[:, None] * (K // 16) + block[None, :]).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(w), sw, "e2m1", acc)
    rank = tl.arange(0, Rank)
    lo = tl.load(Down + row[:, None] * Rank + rank[None, :], row[:, None] < M, 0)
    hi = tl.load(Up + col[:, None] * Rank + rank[None, :])
    acc = tl.dot(lo, tl.trans(hi), acc)
    pair = (acc * tl.load(Alpha)).to(tl.bfloat16).to(tl.float32)
    gate, up = pair.reshape(BM, BN // 2, 2).split()
    swish = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    middle = (swish * up).to(tl.bfloat16).to(tl.float32)
    result = tl.clamp(middle * 4, -448.0, 448.0).to(tl.float8e4nv)
    n = tl.program_id(1) * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(Out + row[:, None] * Mid + n[None, :], result.to(tl.uint8, bitcast=True), row[:, None] < M)


TILES = (
    (32, 64, 128, 4),
    (32, 128, 128, 4),
    (64, 128, 128, 4),
    (64, 128, 256, 8),
    (64, 256, 128, 8),
    (128, 128, 128, 8),
)


def compile_tiles(directory, k=1024, mid=3584, rank=32):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    directory.mkdir(exist_ok=True, parents=True)
    spec = []
    for bm, bn, bk, warps in TILES:
        signature = ["*u8", "*u8", "*u8", "*u8", "*bf16", "*bf16", "*fp32", "*u8", "i32"]
        values = dict(zip(_fused.arg_names[len(signature) :], (k, mid, rank, bm, bn, bk), strict=True))
        types = dict(zip(_fused.arg_names, signature))
        types.update({key: "constexpr" for key in values})
        kernel = triton.compile(
            ASTSource(_fused, types, values),
            target=GPUTarget("cuda", 120, 32),
            options=dict(num_warps=warps, num_stages=2),
        )
        meta = kernel.metadata
        if meta.global_scratch_size or getattr(meta, "profile_scratch_size", 0):
            raise ValueError("launcher requires scratch-free lowering")
        entry = kernel.asm["ptx"].split(".visible .entry ", 1)[1].split(")", 1)[0]
        if entry.count(".param") != 11 or "kind::mxf4nvf4.block_scale" not in kernel.asm["ptx"]:
            raise ValueError("compiler did not generate the expected native FP4 kernel signature")
        f = directory / f"{bm}-{bn}-{bk}-{warps}.cubin"
        f.write_bytes(kernel.asm["cubin"])
        spec.append(
            dict(
                file=f.name, tile=[bm, bn, bk, warps], shared=meta.shared, symbol=meta.name, sha256=digest(f)
            )
        )
    (directory / "build.json").write_text(
        json.dumps(dict(triton=triton.__version__, k=k, mid=mid, rank=rank, tiles=spec), indent=2) + "\n"
    )


class Driver:
    def __init__(self, directory):
        self.lib = C.CDLL("libcuda.so.1")
        self.modules = []
        self.kernels = []
        self.build = json.loads((directory / "build.json").read_text())
        for entry in self.build["tiles"]:
            path = directory / entry["file"]
            if digest(path) != entry["sha256"]:
                raise ValueError("compiled kernel changed")
            module, func = C.c_void_p(), C.c_void_p()
            self.check(self.lib.cuModuleLoad(C.byref(module), str(path).encode()))
            self.modules.append(module)
            self.check(self.lib.cuModuleGetFunction(C.byref(func), module, entry["symbol"].encode()))
            if entry["shared"] > 48 * 1024:
                self.check(self.lib.cuFuncSetAttribute(func, 8, entry["shared"]))
            self.kernels.append((entry, func))

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"CUDA driver status {status}")

    def launch(self, kernel, tensors, m, n):
        entry, func = kernel
        bm, bn, _, warps = entry["tile"]
        vals = [C.c_uint64(t.data_ptr()) for t in tensors] + [C.c_int32(m), C.c_uint64(), C.c_uint64()]
        params = (C.c_void_p * len(vals))(*(C.addressof(v) for v in vals))
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(
            self.lib.cuLaunchKernel(
                func, triton.cdiv(m, bm), n // bn, 1, warps * 32, 1, 1, entry["shared"], stream, params, None
            )
        )

    def close(self):
        for module in self.modules:
            self.check(self.lib.cuModuleUnload(module))


@torch.inference_mode()
def study(package, panel, directory):
    from .fp4_input_pair import capture_gates, graph_ms

    worker = load_worker(package, "fused_fp4")
    rows = list(map(json.loads, panel.read_text().splitlines()[:4]))
    name, gate, inputs = capture_gates(worker.model, rows)["mlp"]
    n, rank = gate.up.shape
    mid, k = n // 2, gate.down.size(0)
    output = torch.arange(mid, device=inputs.device)
    order = torch.stack((output, output + mid), dim=1).flatten()
    groups = torch.arange(k // 16, device=inputs.device)
    addr = (
        (order[:, None] // 128 * (k // 64) + groups // 4) * 512
        + order[:, None] % 32 * 16
        + order[:, None] % 128 // 32 * 4
        + groups % 4
    )
    w, sw, up = gate.codes[order], gate.blocks[addr], gate.up[order]
    driver = Driver(directory)
    if (k, mid, rank) != tuple(driver.build[key] for key in ("k", "mid", "rank")):
        raise ValueError("compiled tiles differ from the calibrated model geometry")
    results = {}
    for m in (320, 1024, 1208, 4096):
        x = inputs[torch.arange(m, device=inputs.device) % len(inputs)].contiguous()
        physical = triton.cdiv(m, 128) * 128
        a = x.new_empty((m, k // 2), dtype=torch.uint8)
        sa = x.new_empty((physical, k // 16), dtype=torch.uint8)
        gate.quantize[(k // 64, physical // 128)](
            x,
            gate.scale,
            a,
            sa.view(torch.float8_e4m3fn),
            *x.stride(),
            m,
            k,
            USE_TENSOR_SCALE=True,
            MASK_SCALES=(m != physical),
        )
        low = x @ gate.down
        paired = x.new_empty((m, n))
        packed = x.new_empty((m, mid), dtype=torch.uint8)

        def parent():
            mm_nvfp4_svdquant(
                a,
                gate.codes,
                sa.flatten(),
                gate.blocks,
                gate.alpha,
                low,
                gate.up,
                out=paired,
                backend="cute-dsl",
            )
            _swiglu_encode[(m, triton.cdiv(mid, 256))](paired, packed, m, mid, 256)

        parent()
        correct = packed.clone().view(torch.float8_e4m3fn).float()
        denominator = correct.norm()
        reference_ms = graph_ms(parent)
        trials = []
        for kernel in driver.kernels:
            bm, bn, bk, warps = kernel[0]["tile"]

            def fused():
                driver.launch(kernel, (a, sa, w, sw, low, up, gate.alpha, packed), m, n)

            fused()
            actual = packed.view(torch.float8_e4m3fn).float()
            trials.append(
                dict(
                    tile=[bm, bn, bk, warps],
                    ms=graph_ms(fused),
                    relative=((actual - correct).norm() / denominator).item(),
                    exact=(actual == correct).float().mean().item(),
                )
            )
        results[m] = dict(reference_ms=reference_ms, trials=trials)
        print(m, reference_ms, min(trials, key=lambda t: t["ms"]), flush=True)
    driver.close()
    return dict(
        package=package_hashes(package), name=name, panel=digest(panel), build=driver.build, results=results
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    build = commands.add_parser("compile", help="build scratch-free SM120 cubins in the Triton 3.8 environment")
    build.add_argument("directory", type=Path)
    build.add_argument("--width", type=int, default=1024)
    build.add_argument("--intermediate", type=int, default=3584)
    build.add_argument("--rank", type=int, default=32)
    measure = commands.add_parser("measure", help="time the cubins against the installed model's product")
    for key in ("package", "panel", "directory", "output"):
        measure.add_argument(key, type=Path)
    args = p.parse_args()
    if args.command == "compile":
        compile_tiles(args.directory, args.width, args.intermediate, args.rank)
    else:
        report = study(args.package, args.panel, args.directory)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
