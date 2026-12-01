"""Apply the same signed, orthogonal block transform to both GEMM operands."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(Input, Signs, Out, count, width: tl.constexpr, Block: tl.constexpr, Steps: tl.constexpr):
    lane = tl.arange(0, Block)
    i = tl.program_id(0) * Block + lane
    x = tl.load(Input + i, i < count, 0).to(tl.float32)
    x *= tl.load(Signs + i % width).to(tl.float32)
    for bit in tl.static_range(Steps):
        stride = 1 << bit
        other = tl.gather(x, lane ^ stride, 0)
        x = tl.where((lane & stride) == 0, x + other, other - x)
    tl.store(Out + i, x * (2. ** (-.5 * Steps)), i < count)


def rotate(x, signs, group=16):
    width = x.size(-1)
    if group not in (16, 64) or width % group or signs.numel() != width:
        raise ValueError("Hadamard blocks require complete signed groups of 16 or 64 input channels")
    x = x.contiguous()
    out = torch.empty_like(x)
    _rotate[(triton.cdiv(x.numel(), 256),)](x, signs, out, x.numel(), width, 256, group.bit_length() - 1)
    return out
