"""Choose a per-token, per-16-channel NVFP4 activation scale by reconstruction loss."""

import triton
import triton.language as tl
from torchao.prototype.mx_formats.kernels import convert_fp32_to_fp4_packed


@triton.jit
def _candidate(values, peak, tensor_scale, top: tl.constexpr):
    scale = tl.clamp((peak / top) / tensor_scale, 1.5258789e-5, 448.).to(tl.float8e4nv)
    unit = scale.to(tl.float32) * tensor_scale
    z = tl.abs(values) / tl.maximum(unit[:, :, None], 1e-30)
    # The seven midpoints separate the eight E2M1 magnitudes.
    q = (.5 * ((z > .25).to(tl.float32) + (z > .75).to(tl.float32) +
               (z > 1.25).to(tl.float32) + (z > 1.75).to(tl.float32)) +
         (z > 2.5).to(tl.float32) + (z > 3.5).to(tl.float32) + 2 * (z > 5.).to(tl.float32))
    diff = q * unit[:, :, None] - tl.abs(values)
    return scale.to(tl.uint8, bitcast=True), tl.sum(diff * diff, 2)


@triton.jit
def quantize_nvfp4_triton_kernel(X, TensorScale, Codes, Scales, stride_m, stride_k, M, K,
                                 USE_TENSOR_SCALE: tl.constexpr, MASK_SCALES: tl.constexpr):
    tl.static_assert(USE_TENSOR_SCALE)
    rows = tl.program_id(1) * 128 + tl.arange(0, 128)
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    x = tl.load(X + rows[:, None] * stride_m + cols[None, :] * stride_k,
                (rows[:, None] < M) & (cols[None, :] < K), 0).to(tl.float32).reshape(128, 4, 16)
    global_scale = tl.load(TensorScale)
    peak = tl.max(tl.abs(x), 2)
    six, e6 = _candidate(x, peak, global_scale, 6.)
    four, e4 = _candidate(x, peak, global_scale, 4.)
    bits = tl.where(e4 < e6, four, six)
    sf = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    z = tl.div_rn(x, sf[:, :, None] * global_scale)
    packed = convert_fp32_to_fp4_packed(z.reshape(128, 32, 2).split())
    byte = tl.program_id(0) * 32 + tl.arange(0, 32)
    tl.store(Codes + rows[:, None] * (K // 2) + byte[None, :], packed,
             (rows[:, None] < M) & (byte[None, :] < K // 2))
    group = tl.program_id(0) * 4 + tl.arange(0, 4)
    addr = ((rows[:, None] // 128 * tl.cdiv(K, 64) + group[None, :] // 4) * 512
            + rows[:, None] % 32 * 16 + rows[:, None] % 128 // 32 * 4 + group[None, :] % 4)
    tl.store(Scales + addr, tl.where(rows[:, None] < M, bits, 0).to(tl.float8e4nv, bitcast=True))
