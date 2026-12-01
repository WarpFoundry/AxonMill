"""Score adaptive input scales with native E2M1 conversion on measured SM120 layouts."""

import torch
import triton
import triton.language as tl
from torchao.prototype.mx_formats.kernels import convert_fp32_to_fp4_packed


@triton.jit
def _score(x, peak, gain, Top: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    scale = tl.clamp((peak / Top) / gain, 1.5258789e-5, 448.0).to(tl.float8e4nv)
    unit = scale.to(tl.float32) * gain
    normalized = tl.div_rn(x, unit[:, :, None])
    packed = convert_fp32_to_fp4_packed(normalized.reshape(BM, BK // 2, 2).split())
    # PTX puts the first source in the high nibble. Decode both E2M1
    # magnitudes on the tensor's real element order for reconstruction loss.
    hi, lo = tl.inline_asm_elementwise(
        asm="""{ .reg .b8 src, b, c, d; .reg .b32 pair; .reg .f16 high, low;
                 mov.b32 {src,b,c,d}, $2;
                 cvt.rn.f16x2.e2m1x2 pair, src;
                 mov.b32 {low,high}, pair;
                 cvt.f32.f16 $0, high; cvt.f32.f16 $1, low; }""",
        constraints="=f,=f,r",
        args=[packed.to(tl.uint32)],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )
    decoded = tl.join(hi, lo).reshape(BM, BK // 16, 16)
    error = decoded * unit[:, :, None] - x
    return scale.to(tl.uint8, bitcast=True), packed, tl.sum(error * error, 2)


@triton.jit(do_not_specialize=["Rows"])
def _pack(X, Gain, Codes, Blocks, Rows, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    tile = tl.program_id(1) * BK
    cols = tile + tl.arange(0, BK)
    x = tl.load(X + rows[:, None] * K + cols[None, :], rows[:, None] < Rows, 0)
    x = x.to(tl.float32).reshape(BM, BK // 16, 16)
    peak = tl.max(tl.abs(x), 2)
    gain = tl.load(Gain)
    six, p6, loss6 = _score(x, peak, gain, 6.0, BM, BK)
    four, p4, loss4 = _score(x, peak, gain, 4.0, BM, BK)
    select = loss4 < loss6
    packed = tl.where(select[:, :, None], p4.reshape(BM, BK // 16, 8), p6.reshape(BM, BK // 16, 8)).reshape(
        BM, BK // 2
    )
    pos = rows[:, None] * (K // 2) + tile // 2 + tl.arange(0, BK // 2)[None, :]
    tl.store(Codes + pos, packed, rows[:, None] < Rows)
    group = tile // 16 + tl.arange(0, BK // 16)
    addr = (
        (rows[:, None] // 128 * (K // 64) + group[None, :] // 4) * 512
        + rows[:, None] % 32 * 16
        + rows[:, None] % 128 // 32 * 4
        + group[None, :] % 4
    )
    tl.store(Blocks + addr, tl.where(rows[:, None] < Rows, tl.where(select, four, six), 0))


def bind(model, root, stage):
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("hardware adaptive activation packing was verified on SM120")
    bm, bk, warps = stage["tile"]
    gates = []
    for module in model.modules():
        gate = getattr(module, "svd_prefill", None) or getattr(module, "_axon_input_pair_gate", None)
        if (
            gate is not None
            and gate.down.size(0) == stage["width"]
            and gate.quantize.__module__.endswith(".adaptive_fp4_input")
        ):
            gates.append(gate)
    if not gates:
        raise ValueError("no matching adaptive FP4 prefill projections")
    for gate in gates:

        def pack(x, codes, scales, gate=gate):
            rows, k = x.shape
            if not x.is_contiguous():
                return False
            grid = (triton.cdiv(rows, 128) * 128 // bm, k // bk)
            _pack[grid](x, gate.scale, codes, scales.view(torch.uint8), rows, k, bm, bk, num_warps=warps)
            return True

        gate.hardware_pack = pack
    return dict(operator="hardware-adaptive-fp4-pack", bound_layers=len(gates))
