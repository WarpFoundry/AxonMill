"""Reuse identical Qwen3 projection inputs with the SM120 Transformers FP8 kernel."""

import torch


def pin_cuda_kernel(revision):
    """Load the requested finegrained-FP8 CUDA build from the worker's local HF cache."""
    from pathlib import Path
    from huggingface_hub import hf_hub_download
    from kernels import get_local_kernel
    from transformers.integrations.hub_kernels import _KERNEL_MODULE_MAPPING

    metadata = hf_hub_download('kernels-community/finegrained-fp8', 'build/torch-cuda/metadata.json',
                               revision=revision, local_files_only=True)
    _KERNEL_MODULE_MAPPING['finegrained-fp8'] = get_local_kernel(Path(metadata).parents[2], backend='cuda')


def bind(model):
    from transformers.integrations.finegrained_fp8 import FP8Linear, _load_finegrained_fp8_kernel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3MLP

    if model.config.model_type != "qwen3" or model.training:
        raise ValueError("expected a Qwen3 inference target")
    ops = _load_finegrained_fp8_kernel()
    members = {layer: (None, 0, 1) for layer in model.modules() if type(layer) is FP8Linear}
    if not members:
        raise ValueError("no Transformers FP8Linear projections")
    for layer in model.modules():
        if type(layer) is Qwen3Attention:
            group = (layer.q_proj, layer.k_proj, layer.v_proj)
        elif type(layer) is Qwen3MLP:
            group = (layer.gate_proj, layer.up_proj)
        else:
            continue
        if all(part in members for part in group) and len({tuple(part.block_size) for part in group}) == 1:
            state = {}
            for index, part in enumerate(group):
                members[part] = state, index, len(group)

    def wrapper(layer, shared, index, length):
        weight, bias = layer.weight, layer.bias
        block = layer.block_size
        if (weight.device.type != "cuda" or torch.cuda.get_device_capability(weight.device) != (12, 0)
                or weight.dtype != torch.float8_e4m3fn or hasattr(weight, "to_local")
                or layer.activation_scale is not None or not block
                or "forward" in vars(layer)
                or layer.weight_scale_inv.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("expected dynamic block FP8 with floating scales on SM120")
        scale = layer.weight_scale_inv.detach().float()

        def forward(x):
            if shared is not None and index and shared.get("input") is x and shared["next"] == index:
                quantized, row_scale = shared["quantized"]
            else:
                quantized, row_scale = ops.act_quant(x, block[1])
            if shared is not None:
                if index + 1 < length:
                    shared.update(input=x, quantized=(quantized, row_scale), next=index + 1)
                else:
                    shared.clear()
            out = ops.matmul(quantized, weight, row_scale, scale, block, x.dtype)
            if bias is not None:
                out.add_(bias)
            return out

        return forward

    for layer, (shared, index, length) in members.items():
        layer.forward = wrapper(layer, shared, index, length)
    return {"operator": "fp8-shared-input", "projections": len(members)}
