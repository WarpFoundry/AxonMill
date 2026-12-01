"""Pack NVFP4 inputs while accumulating their BF16 residual projection."""

import triton
import triton.language as tl
from torchao.prototype.mx_formats.kernels import convert_fp32_to_fp4_packed


@triton.jit
def _prepare(X, Weight, Gain, Codes, Scales, Low, M, K: tl.constexpr, R: tl.constexpr,
             BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.arange(0, BK)
    rank = tl.arange(0, R)
    acc = tl.full((BM, R), 0, tl.float32)
    gain = tl.load(Gain)
    for tile in range(K // BK):
        cols = tile * BK + columns
        x = tl.load(X + rows[:, None] * K + cols[None, :], rows[:, None] < M, 0)
        w = tl.load(Weight + cols[:, None] * R + rank[None, :])
        acc = tl.dot(x, w, acc)
        blocks = x.to(tl.float32).reshape(BM, BK // 16, 16)
        peak = tl.max(tl.abs(blocks), 2)
        scale = tl.clamp((peak / 6.) / gain, 1.5258789e-5, 448.).to(tl.float8e4nv)
        scaled = tl.div_rn(blocks, gain * scale.to(tl.float32)[:, :, None])
        packed = convert_fp32_to_fp4_packed(scaled.reshape(BM, BK // 2, 2).split())
        byte = tile * (BK // 2) + tl.arange(0, BK // 2)
        tl.store(Codes + rows[:, None] * (K // 2) + byte[None, :], packed, rows[:, None] < M)
        group = tile * (BK // 16) + tl.arange(0, BK // 16)
        addr = ((rows[:, None] // 128 * (K // 64) + group[None, :] // 4) * 512
                + rows[:, None] % 32 * 16 + rows[:, None] % 128 // 32 * 4 + group[None, :] % 4)
        tl.store(Scales + addr, tl.where(rows[:, None] < M, scale.to(tl.uint8, bitcast=True), 0))
    tl.store(Low + rows[:, None] * R + rank[None, :], acc, rows[:, None] < M)


def prepare(x, weight, gain, codes, scales, low, tile):
    m, k = x.shape
    bm, bk, warps = tile
    if not x.is_contiguous() or not weight.is_contiguous() or k % bk:
        raise ValueError("tile requires contiguous weights and a divisible input width")
    # Initialize the complete hardware scale tile, including unused physical rows.
    programs = triton.cdiv(m, 128) * 128 // bm
    _prepare[(programs,)](x, weight, gain, codes, scales, low, m, k, weight.size(1),
                          bm, bk, num_warps=warps)


def configure(gate, routes):
    """Resolve and warm exact geometries before the serving worker captures its graphs."""
    import torch
    from flashinfer.gemm.gemm_svdquant import _sm120_nvfp4_svdquant_runner
    from flashinfer.utils import device_support_pdl

    n, rank = gate.up.shape
    k = gate.down.size(0)
    runner = _sm120_nvfp4_svdquant_runner(device_support_pdl(gate.codes.device))
    for route in routes:
        m, output, width, r = route["shape"]
        if (output, width, r) != (n, k, rank):
            raise ValueError("measured FP4 route differs from the calibrated projection geometry")
        if m in gate.routes or m < gate.minimum_rows:
            raise ValueError("invalid or duplicate FP4 row count")
        pack = route.get("prepare")
        if pack and (len(pack) != 3 or pack[0] not in (16, 32, 64) or pack[1] not in (64, 128, 256)
                     or pack[2] not in (4, 8) or k % pack[1] or rank not in (16, 32, 64)):
            raise ValueError("unsupported activation packing tile")
        product = route.get("product")
        tactic = (tuple(product[0]), product[1], product[2]) if product else None
        if tactic:
            x = torch.zeros((m, k // 2), device=gate.codes.device, dtype=torch.uint8)
            sf = x.new_zeros(triton.cdiv(m, 128) * 128 * triton.cdiv(k, 64) * 4)
            low = gate.down.new_zeros((m, rank))
            out = low.new_empty((m, n))
            args = [x, gate.codes, sf, gate.blocks, gate.alpha, low, gate.up, None, out]
            if tactic not in runner.get_valid_tactics(args, None):
                raise ValueError("unsupported compensated GEMM tile")
            runner(inputs=args, tactic=tactic)
        gate.routes[m] = (pack, runner if tactic else None, tactic)
        if pack:
            gate(gate.down.new_zeros((m, k)))
