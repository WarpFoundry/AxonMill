"""CuTe DeltaNet execution for measured singleton prefix graph capacities."""

from functools import partial
from importlib.metadata import version

import cutlass
import torch
import triton
import triton.language as tl
from flashinfer.experimental.gdn_sm120_cute._api import build_plan
from flashinfer.experimental.gdn_sm120_cute.consumer import FusedForward32
from flashinfer.experimental.gdn_sm120_cute.preprocess import Inverse32, Prefix32, launch


@triton.jit
def _mask_tail(G, Beta, End, Rows: tl.constexpr, Heads: tl.constexpr, Block: tl.constexpr):
    i = tl.program_id(0) * Block + tl.arange(0, Block)
    suffix = (i < Rows * Heads) & (i // Heads >= tl.load(End))
    tl.store(G + i, 0., suffix)
    tl.store(Beta + i, 0., suffix)


def schedule(device, heads, width, tile):
    if tile != 64:
        raise ValueError("the static-buffer adapter requires a 64-channel consumer")
    plan = build_plan([width], heads, device, torch.int32, auto_cp=False)
    slots = len(plan.indices)
    segments = len(plan.segments)
    prefix_op = Prefix32(heads, slots, torch.int32, torch.float32)
    inverse_op = Inverse32(cutlass.BFloat16, heads, heads, slots, torch.int32, torch.float32)
    consumer = FusedForward32(cutlass.BFloat16, heads, heads, segments, torch.int32, torch.float32,
                              has_initial=False, initial_v_first=True, final_v_first=True,
                              store_final=True, g_dtype=torch.float32, b_dtype=torch.float32)
    # These tensors belong to one prefix graph and are shared across serial layers.
    # CuTe's allocating wrappers create temporaries during CUDA graph capture.
    prefix = torch.empty((width, heads), device=device, dtype=torch.float32)
    inverse = torch.empty((width, heads, 32), device=device, dtype=torch.bfloat16)
    out = torch.empty((width, heads, 128), device=device, dtype=torch.bfloat16)
    state = torch.empty((1, heads, 128, 128), device=device, dtype=torch.float32)
    dummy = torch.empty(1, device=device, dtype=torch.float32)
    scale = cutlass.Float32(128**-0.5)

    def execute(q, k, v, g, beta, end):
        # Neutral tail gates preserve the live state at the device-supplied end.
        _mask_tail[(triton.cdiv(width * heads, 256),)](g, beta, end, width, heads, 256)
        launch(prefix_op, (g, plan.indices, prefix, slots), device)
        launch(inverse_op, (k, beta, plan.indices, inverse, slots), device)
        launch(consumer, (q, k, v, inverse, prefix, beta, plan.segments, dummy, out, state,
                          scale, segments), device)
        return out, state

    return execute


def bind(model, root, stage):
    body = model.model.language_model
    device = body.embed_tokens.weight.device
    props = torch.cuda.get_device_properties(device)
    if ((props.major, props.minor) != (12, 0) or props.multi_processor_count != stage["sms"]
            or version("flashinfer-python") != stage["flashinfer"]):
        raise ValueError("the measured CuTe recurrence does not match this worker")
    layers = [layer.linear_attn for layer in body.layers if layer.layer_type == "linear_attention"]
    if not layers or any(not hasattr(layer, "normalized_qkv_prefill") or layer.head_k_dim != 128
                         or layer.head_v_dim != 128 or layer.num_k_heads != stage["heads"]
                         or layer.num_v_heads != stage["heads"] for layer in layers):
        raise ValueError("the measured recurrence requires normalized equal-head inputs")
    body._axon_recurrence_plans = {width: partial(schedule, device, stage["heads"], width, stage["tile"])
                                   for width in stage["widths"]}
    return dict(operator="singleton-cute-recurrence", widths=stage["widths"], tile=stage["tile"],
                layers=len(layers))
