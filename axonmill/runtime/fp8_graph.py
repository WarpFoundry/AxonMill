"""Capture a fixed-width FP8 verifier using stable Triton input and output storage."""

import importlib

import torch

from .fp8_packed import PackedLinear


def _wrap(linear, weight, scale, block, width, dtype, ops):
    ordinary = linear.forward
    n, k = weight.shape
    source = torch.empty((1, width, k), device=weight.device, dtype=dtype)
    output = source.new_empty((1, width, n))
    tile = ops.adaptive_block_size_m(width)
    block_n, block_k = block
    grid = ((width + tile - 1) // tile, (n + block_n - 1) // block_n)

    def forward(x):
        if not torch.cuda.is_current_stream_capturing():
            return ordinary(x)
        if x.shape != source.shape or x.dtype != dtype:
            raise ValueError("FP8 verifier capture differs from its declared activation shape or dtype")
        # CUDA graph-local tensors have no queryable device address during
        # capture with the private async allocator. The copy itself is captured.
        source.copy_(x)
        ops.w8a8_block_dynamic_fp8_matmul_kernel[grid](
            source, weight, output, scale, width, n, k,
            source.stride(-2), source.stride(-1), weight.stride(1), weight.stride(0),
            output.stride(-2), output.stride(-1), scale.stride(1), scale.stride(0),
            BLOCK_SIZE_M=tile, BLOCK_SIZE_N=block_n, BLOCK_SIZE_K=block_k,
            GROUP_SIZE_M=ops.GROUP_SIZE_M,
        )
        return output

    return forward


def bind(model, width):
    from transformers.integrations.finegrained_fp8 import FP8Linear, load_finegrained_fp8_kernel

    ops = importlib.import_module(load_finegrained_fp8_kernel().matmul.__module__)
    dtype = model.get_input_embeddings().weight.dtype
    if width < 1:
        raise ValueError("FP8 verifier width must be positive")
    count = 0
    for layer in model.modules():
        if isinstance(layer, PackedLinear):
            weight, scale, block = layer.weight, layer.scale, layer.block
        elif type(layer) is FP8Linear:
            if layer.bias is not None or layer.activation_scale is not None:
                raise ValueError("FP8 verifier requires dynamic, bias-free projections")
            weight, scale, block = layer.weight, layer.weight_scale_inv, layer.block_size
        else:
            continue
        if (not block or len(block) != 2 or min(block) <= 0 or tuple(block) == tuple(weight.shape)
                or weight.dtype != torch.float8_e4m3fn or scale.dtype not in (torch.float32, torch.bfloat16)
                or not weight.is_contiguous()
                or scale.shape != tuple((size + tile - 1) // tile for size, tile in zip(weight.shape, block))):
            raise ValueError("FP8 verifier requires block-scaled E4M3 matrices with floating scales")
        layer.forward = _wrap(layer, weight, scale, block, width, dtype, ops)
        count += 1
    if not count:
        raise ValueError("no block-scaled FP8 verifier projections")
    return count
