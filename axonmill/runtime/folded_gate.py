"""Pack the input and a rank-32 latent into one SM120 block-scaled GEMM."""

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file
from torchao.prototype.mx_formats.utils import from_blocked, to_blocked

from .hardware_fp4_pack import _score


@triton.jit
def _residual(values, unit):
    u = unit[:, :, None]
    magnitude = tl.abs(tl.div_rn(values, tl.maximum(u, 1e-30)))
    rounded = (
        0.5
        * (
            (magnitude > 0.25).to(tl.float32)
            + (magnitude >= 0.75).to(tl.float32)
            + (magnitude > 1.25).to(tl.float32)
            + (magnitude >= 1.75).to(tl.float32)
        )
        + (magnitude > 2.5).to(tl.float32)
        + (magnitude >= 3.5).to(tl.float32)
        + 2 * (magnitude > 5).to(tl.float32)
    )
    return values - tl.where(values < 0, -rounded, rounded) * u


@triton.jit
def _write(
    Codes,
    Scales,
    row,
    physical,
    rows,
    first,
    codes,
    raw,
    Stride: tl.constexpr,
    T: tl.constexpr,
    C: tl.constexpr,
):
    col = first // 2 + tl.arange(0, C // 2)
    tl.store(Codes + row[:, None] * (Stride // 2) + col[None, :], codes, row[:, None] < physical)
    group = first // 16 + tl.arange(0, C // 16)
    addr = (
        (row[:, None] // 128 * (Stride // 64) + group[None, :] // 4) * 512
        + row[:, None] % 32 * 16
        + row[:, None] % 128 // 32 * 4
        + group[None, :] % 4
    )
    tl.store(Scales + addr, tl.where(row[:, None] < rows, raw, 0))


@triton.jit
def _candidate(x, gain, BM: tl.constexpr, BC: tl.constexpr):
    peak = tl.max(tl.abs(x), 2)
    a, p, l = _score(x, peak, gain, 6.0, BM, BC)
    b, q, h = _score(x, peak, gain, 4.0, BM, BC)
    win = h < l
    return tl.where(win[:, :, None], q.reshape(BM, BC // 16, 8), p.reshape(BM, BC // 16, 8)).reshape(
        BM, BC // 2
    ), tl.where(win, b, a)


@triton.jit
def _input(
    X,
    Down,
    Low,
    Gain,
    Codes,
    Scales,
    Rows,
    Physical,
    K: tl.constexpr,
    R: tl.constexpr,
    Factor: tl.constexpr,
    T: tl.constexpr,
    BK: tl.constexpr,
    UseMM: tl.constexpr,
    Terms: tl.constexpr,
):
    row = tl.program_id(0) * T + tl.arange(0, T)
    tile = tl.program_id(1)
    stride: tl.constexpr = K + R * Terms
    if tile < K // BK:
        col = tile * BK + tl.arange(0, BK)
        x = (
            tl.load(X + row[:, None] * K + col[None, :], row[:, None] < Rows, 0)
            .to(tl.float32)
            .reshape(T, BK // 16, 16)
        )
        packed, raw = _candidate(x, tl.load(Gain), T, BK)
        _write(Codes, Scales, row, Physical, Rows, tile * BK, packed, raw, stride, T, BK)
    else:
        rank = tl.arange(0, R)
        if UseMM:
            low = tl.load(Low + row[:, None] * R + rank[None, :], row[:, None] < Rows, 0)
        else:
            acc = tl.full((T, R), 0, tl.float32)
            for block in range(K // 64):
                cols = block * 64 + tl.arange(0, 64)
                tile_x = tl.load(X + row[:, None] * K + cols[None, :], row[:, None] < Rows, 0)
                w = tl.load(Down + cols[:, None] * R + rank[None, :])
                acc = tl.dot(tile_x, w, acc)
            low = acc.to(tl.bfloat16)
        y = (low.to(tl.float32) * Factor).reshape(T, R // 16, 16)
        p, a = _candidate(y, 1.0, T, R)
        s = a.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        q, b = _candidate(_residual(y, s), 1.0, T, R)
        _write(Codes, Scales, row, Physical, Rows, K, p, a, stride, T, R)
        _write(Codes, Scales, row, Physical, Rows, K + R, q, b, stride, T, R)
        if Terms == 4:
            _write(Codes, Scales, row, Physical, Rows, K + 2 * R, p, a, stride, T, R)
            _write(Codes, Scales, row, Physical, Rows, K + 3 * R, q, b, stride, T, R)


def exact_scale_boost(blocks):
    """Choose the largest allowed power of two that preserves every E4M3 scale."""
    primary = blocks.view(torch.float8_e4m3fn).float()
    for boost in (16, 8, 4, 2, 1):
        restored = (primary / boost).to(torch.float8_e4m3fn).float() * boost
        if torch.equal(restored, primary):
            return boost
    raise ValueError("invalid primary FP4 scales")


class FoldedProjection:
    def __init__(self, gate, tail_codes, tail_blocks, factor, config, kernels, boost=16):
        self.down, self.gain = gate.down, gate.scale
        self.k, r = self.down.shape
        self.n = gate.up.size(0)
        self.factor = factor
        self.alpha = gate.alpha * boost
        if (
            r != 32
            or self.k % 128
            or not self.down.is_contiguous()
            or tail_codes.shape != (self.n, 64)
            or tail_blocks.shape != (self.n, 8)
        ):
            raise ValueError("incompatible folded projection geometry")
        primary = from_blocked(gate.blocks, self.n, self.k // 16).view(torch.float8_e4m3fn).float()
        small = (primary / boost).to(torch.float8_e4m3fn)
        if not torch.equal(small.float() * boost, primary):
            raise ValueError("folding would change a primary projection scale")
        self.codes = torch.cat((gate.codes, tail_codes), 1)
        self.blocks = to_blocked(torch.cat((small.view(torch.uint8), tail_blocks), 1)).flatten()
        self.routes = []
        from flashinfer.gemm.gemm_base import _B12X_MM_FP4_KERNEL_CACHE, _b12x_gemm_fp4_runner
        runner = _b12x_gemm_fp4_runner(12, 0, False, torch.bfloat16, True)
        for route in config:
            tile, swap, prefetch = route["matrix"], route["swap"], route["prefetch"]
            tactic = (tuple(tile), (1, 1), swap, prefetch, "sm120", None)
            key = (16, *tactic, False, torch.bfloat16)
            if key not in kernels:
                m = triton.cdiv(route["low"], 16) * 16
                a = self.codes.new_zeros(m, self.codes.size(1))
                sf = a.new_zeros(triton.cdiv(m, 128) * 128 * ((self.k + 128) // 16))
                target = self.down.new_empty(m, self.n)
                args = [a, self.codes.T, sf, self.blocks, self.alpha, None, target, None, None, None]
                if tactic not in runner.get_valid_tactics(args, None):
                    raise ValueError("unsupported folded FP4 tactic")
                runner.forward(args, tactic=tactic)
                kernels[key], _ = _B12X_MM_FP4_KERNEL_CACHE[(self.down.device.index, key)]
            self.routes.append((route["low"], route["high"], route["encoder"], kernels[key]))

    def __call__(self, x, out, scratch):
        m = x.numel() // self.k
        route = next(((tile, fn) for lo, hi, tile, fn in self.routes if lo <= m <= hi), None)
        if route is None or not x.is_contiguous():
            return None
        tile, gemm = route
        physical = triton.cdiv(m, 16) * 16
        groups = triton.cdiv(m, 128)
        stride = self.k + 128

        def buffer(name, shape, dtype):
            key = ("folded_gate", name, shape, dtype)
            if scratch is None:
                return x.new_empty(shape, dtype=dtype)
            if key not in scratch:
                scratch[key] = x.new_empty(shape, dtype=dtype)
            return scratch[key]

        a = buffer("a", (physical, stride // 2), torch.uint8)
        sf = buffer("scales", (groups * 128 * (stride // 16),), torch.uint8)
        target = (
            out.view(m, self.n)
            if out is not None and physical == m
            else buffer("result", (physical, self.n), x.dtype)
        )
        rows = x.view(m, self.k)
        _input[(groups * 8, self.k // tile + 1)](
            rows,
            self.down,
            rows,
            self.gain,
            a,
            sf,
            m,
            physical,
            self.k,
            32,
            self.factor,
            16,
            tile,
            False,
            4,
            num_warps=4,
            enable_fp_fusion=False,
        )
        gemm(
            a,
            self.codes,
            target,
            groups,
            triton.cdiv(self.n, 128),
            stride // 64,
            sf.data_ptr(),
            self.blocks.data_ptr(),
            self.alpha,
        )
        if out is not None and physical != m:
            out.view(m, self.n).copy_(target[:m])
            return out
        return target[:m].view(*x.shape[:-1], self.n)


def bind(model, root, stage):
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("folded FP4 projection requires the measured SM120 target")
    data = load_file(root / "folded_gate.safetensors", device="cuda")
    kernels = {}
    count = 0
    for name, module in model.named_modules():
        gate = getattr(module, "svd_prefill", None) or getattr(module, "_axon_input_pair_gate", None)
        if gate is None or name + ".codes" not in data:
            continue
        n, k = gate.codes.shape
        routes = stage["routes"][f"{n}x{2 * k}"]
        gate.folded = FoldedProjection(
            gate,
            data[name + ".codes"],
            data[name + ".blocks"],
            data[name + ".factor"].item(),
            routes,
            kernels,
        )
        count += 1
    if 3 * count != len(data) or not count:
        raise ValueError("folded weights do not match installed compensated gates")
    return dict(operator="folded-fp4-gate", projections=count, tactics=len(kernels))
