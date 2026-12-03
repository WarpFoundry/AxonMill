"""Capture a fixed-width FP8 verifier using stable Triton input and output storage."""

import importlib

import torch

from .fp8_packed import PackedLinear


def _wrap(linear, weight, scale, block, width, dtype, ops, quant=None, column_tile=0):
    ordinary = linear.forward
    n, k = weight.shape
    source = torch.empty((1, width, k), device=weight.device, dtype=dtype)
    output = source.new_empty((1, width, n))
    block_n, block_k = block
    if column_tile and (block_n, block_k) != (128, 128):
        raise ValueError("explicit verifier column tiles require block-128 FP8 projections")
    tile = min(max(1 << (width - 1).bit_length(), 16), 128) if quant is not None else ops.adaptive_block_size_m(width)
    grid = ((width + tile - 1) // tile, (n + block_n - 1) // block_n)

    if column_tile:
        from .fp8_verify_tile import project as project_tile

    if quant is not None:
        if k % block_k:
            raise ValueError("separate FP8 activation quantization requires complete input groups")
        codes = torch.empty_like(source, dtype=torch.float8_e4m3fn)
        row_scales = source.new_empty((width, k // block_k), dtype=torch.float32)
        scale = scale.float()

        def project():
            quant[(width * k // block_k,)](source, codes, row_scales, BLOCK_SIZE=block_k)
            if column_tile:
                project_tile(codes, weight, row_scales, scale, output, column_tile)
                return
            ops.w8a8_block_fp8_matmul_kernel[grid](
                codes, weight, output, row_scales, scale, width, n, k,
                k, 1, weight.stride(1), weight.stride(0), n, 1,
                row_scales.stride(0), row_scales.stride(1), scale.stride(1), scale.stride(0),
                BLOCK_SIZE_M=tile, BLOCK_SIZE_N=block_n, BLOCK_SIZE_K=block_k, GROUP_SIZE_M=8,
            )
        if column_tile:
            project_tile(codes.zero_(), weight, row_scales.zero_(), scale, output, column_tile)
    elif column_tile:
        scale = scale.float()

        def project():
            project_tile(source, weight, None, scale, output, column_tile, ops.fp8_act_quant_inline)

        source.zero_()
        project()
    else:
        def project():
            ops.w8a8_block_dynamic_fp8_matmul_kernel[grid](
                source, weight, output, scale, width, n, k,
                source.stride(-2), source.stride(-1), weight.stride(1), weight.stride(0),
                output.stride(-2), output.stride(-1), scale.stride(1), scale.stride(0),
                BLOCK_SIZE_M=tile, BLOCK_SIZE_N=block_n, BLOCK_SIZE_K=block_k,
                GROUP_SIZE_M=ops.GROUP_SIZE_M,
            )

    def forward(x):
        if not torch.cuda.is_current_stream_capturing():
            return ordinary(x)
        if x.shape != source.shape or x.dtype != dtype:
            raise ValueError("FP8 verifier capture differs from its declared activation shape or dtype")
        # CUDA graph-local tensors have no queryable device address during
        # capture with the private async allocator. The copy itself is captured.
        source.copy_(x)
        project()
        return output

    return forward


def bind(model, width, *, column_tile=0):
    from transformers.integrations import finegrained_fp8 as fp8

    quant = None
    if hasattr(fp8, "load_finegrained_fp8_kernel"):
        kernels = fp8.load_finegrained_fp8_kernel()
    else:
        kernels = fp8._load_finegrained_fp8_kernel()
        quant = importlib.import_module(kernels.act_quant.__module__)._fp8_act_quant_kernel
    ops = importlib.import_module(kernels.matmul.__module__)
    dtype = model.get_input_embeddings().weight.dtype
    if width < 1:
        raise ValueError("FP8 verifier width must be positive")
    count = 0
    for layer in model.modules():
        if isinstance(layer, PackedLinear):
            weight, scale, block = layer.weight, layer.scale, layer.block
        elif type(layer) is fp8.FP8Linear:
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
        layer.forward = _wrap(layer, weight, scale, block, width, dtype, ops, quant, column_tile)
        count += 1
    if not count:
        raise ValueError("no block-scaled FP8 verifier projections")
    return count
