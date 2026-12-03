"""Small-row FP8 verification GEMM with independent column and quantization tiles."""
import triton
import triton.language as tl


@triton.jit
def _project(Inputs, Weights, InputScale, WeightScale, Output, rows: tl.constexpr,
             n: tl.constexpr, k: tl.constexpr, tile: tl.constexpr, height: tl.constexpr, encode: tl.constexpr):
    columns = tl.program_id(0) * tile + tl.arange(0, tile)
    lanes = tl.arange(0, 128)
    local = tl.arange(0, height)
    source_rows = local % rows
    groups = k // 128
    acc = tl.full((height, tile), 0, tl.float32)
    for group in range(groups):
        offsets = group * 128 + lanes
        x = tl.load(Inputs + source_rows[:, None] * k + offsets[None, :])
        weight = tl.load(Weights + columns[:, None] * k + offsets[None, :])
        if encode is None:
            x_scale = tl.load(InputScale + source_rows * groups + group)
        else:
            x, x_scale = encode(x.to(tl.float32))
        weight_scale = tl.load(WeightScale + (columns // 128) * groups + group)
        acc += tl.dot(x, tl.trans(weight)) * x_scale[:, None] * weight_scale[None, :]
    tl.store(Output + local[:, None] * n + columns[None, :], acc, local[:, None] < rows)


def project(inputs, weights, input_scale, weight_scale, output, tile, encode=None):
    n, k = weights.shape
    rows = inputs.numel() // k
    if (not 1 <= rows <= 64 or tile not in (32, 64, 128) or k % 128 or n % 128
            or not weight_scale.is_contiguous()):
        raise ValueError("verification tiles require aligned block-128 FP8 projections and up to 64 rows")
    height = max(16, triton.next_power_of_2(rows))
    _project[(n // tile,)](inputs, weights, input_scale, weight_scale, output, rows, n, k, tile, height, encode,
                           num_warps=4, num_stages=3)
