"""Tile depthwise convolution across time and write separate contiguous Q/K/V planes."""

import json
from functools import partial
from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit
def _prefill(
    X,
    W,
    Y,
    T,
    B,
    C: tl.constexpr,
    SXB,
    SXC: tl.constexpr,
    SXT: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    tile = tl.program_id(0)
    seq = tl.program_id(2) % B
    part = tl.program_id(2) // B
    t = tile * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    channel = part * C + c
    acc = tl.full((BT, BC), 0, tl.float32)
    for tap in tl.static_range(K):
        pos = t - K + 1 + tap
        x = tl.load(
            X + seq * SXB + pos[:, None] * SXT + channel[None, :] * SXC,
            (pos[:, None] >= 0) & (pos[:, None] < T) & (c[None, :] < C),
            0,
        )
        w = tl.load(W + channel * K + tap, c < C, 0)
        acc = tl.fma(x.to(tl.float32), w[None, :].to(tl.float32), acc)
    z = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(
        Y + ((part * B + seq) * T + t[:, None]) * C + c[None, :],
        z * tl.sigmoid(z),
        (t[:, None] < T) & (c[None, :] < C),
    )


def convolve(x, weights, tune_tiles=False):
    batch, channels, length = x.shape
    width = channels // 3
    out = x.new_empty(3, batch, length, width)
    t, c = 16, 64
    if tune_tiles and width == 2048 and weights.size(-1) == 4:
        if length >= 512:
            t, c = 32, (128 if batch == 1 else 256)
        elif batch == 4:
            t, c = 16, 256
    _prefill[(triton.cdiv(length, t), triton.cdiv(width, c), batch * 3)](
        x,
        weights,
        out,
        length,
        batch,
        width,
        *x.stride(),
        weights.size(-1),
        t,
        c,
    )
    return out.unbind(0)


def bind(model, root, stage):
    count = 0
    prepared = {}
    gate_geometries = set()
    for layer in model.modules():
        cls = type(layer)
        if cls.__name__ not in stage["classes"]:
            continue
        conv = layer.conv1d
        if (
            conv.bias is not None
            or not conv.weight.is_contiguous()
            or conv.weight.dtype != torch.bfloat16
            or conv.groups != conv.out_channels
            or conv.in_channels != conv.out_channels
            or conv.weight.size(1) != 1
            or layer.key_dim != layer.value_dim
            or layer.activation not in ("silu", "swish")
        ):
            raise ValueError("unsupported prefill convolution geometry")
        if stage.get("normalize_qk"):
            from .gdn_conv_norm import normalized_convolve, prepare_convolution
            if (layer.head_k_dim != 128 or layer.head_v_dim != 128 or conv.weight.size(-1) != 4
                    or layer.num_k_heads != layer.num_v_heads or torch.cuda.get_device_capability(conv.weight.device) != (12, 0)):
                raise ValueError("fused Q/K normalization requires the calibrated SM120 DeltaNet head layout")
            geometry = (conv.weight.device, layer.key_dim)
            if geometry not in prepared:
                max_batch = json.loads((root / "runtime.json").read_text())["max_batch"]
                context = json.loads((root / "muxrt_model.json").read_text())["targets"]["cuda"]["context"]
                prepared[geometry] = prepare_convolution(conv.weight, max_batch, context)
            layer.normalized_qkv_prefill = normalized_convolve
        if stage.get("project_gates"):
            from .prefill_gates import prepare
            geometry = (conv.weight.device, tuple(layer.in_proj_a.weight.shape))
            layer.prefill_gates = prepare(layer, warm=geometry not in gate_geometries)
            gate_geometries.add(geometry)
        if stage.get("share_encoding"):
            from .gdn_prefill_precision import input_pair, project_output
            projections = (layer.in_proj_qkv, layer.in_proj_z, layer.out_proj)
            if (not all(hasattr(op, "project_encoded") and op.w.dtype == torch.float8_e4m3fn
                        for op in projections) or layer.norm.bias is not None
                    or layer.norm.activation not in ("swish", "silu")
                    or type(layer.norm).__name__ != "FusedRMSNormGated"):
                raise ValueError("shared GDN encoding requires FP8 projections and BF16 gated RMS")
            layer.prefill_input_pair = MethodType(input_pair, layer)
            layer.prefill_output = MethodType(project_output, layer)
        path = root / f"layout_{cls.__name__}.py"
        scope = dict(cls.forward.__globals__)
        exec(compile(path.read_text(), str(path), "exec"), scope)
        layer.qkv_prefill = partial(convolve, tune_tiles=True) if stage.get("tune_tiles") else convolve
        layer.forward = MethodType(scope["forward"], layer)
        count += 1
    if not count:
        raise ValueError("no matching convolution blocks")
    report = dict(operator="gdn-prefill-conv-layout", bound_layers=count)
    if prepared:
        report["prepared_conv_variants"] = sum(prepared.values())
    if gate_geometries:
        report["prepared_gate_variants"] = 3 * len(gate_geometries)
    return report
