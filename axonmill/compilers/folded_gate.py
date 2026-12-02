"""Encode high and residual terms of the immutable rank-32 output factors offline."""

import math

import torch
import triton
from torchao.prototype.mx_formats.nvfp4_tensor import f4_unpacked_to_f32, unpack_uint4

from .nvfp4_scales import _fit


def fitted(x):
    n, k = x.shape
    codes = x.new_empty(n, k // 2, dtype=torch.uint8)
    blocks = codes.new_empty(n, k // 16)
    _fit[(triton.cdiv(blocks.numel(), 32),)](
        x.contiguous(), x.new_ones(1), codes, blocks, blocks.numel(), 32, enable_fp_fusion=False
    )
    actual = (
        f4_unpacked_to_f32(unpack_uint4(codes)).view(n, k // 16, 16)
        * blocks.view(torch.float8_e4m3fn).float()[:, :, None]
    ).view(n, k)
    return codes, blocks, actual


def tail(up, boost):
    weight = up.float() / boost
    factor = 2.0 ** math.ceil(math.log2(max(weight.abs().max().item(), 1.0e-12) / 1024.0))
    y = weight / factor
    hi, a, effective = fitted(y)
    lo, b, _ = fitted(y - effective)
    return factor, hi, a, lo, b
