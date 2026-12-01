"""Run a fixed-capacity GDN prefill graph with the request length supplied on device."""

import torch
import triton
from flashinfer.gdn_prefill import chunk_gated_delta_rule

from .gdn_conv_layout import _prefill
from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel


class PrefixRecurrence:
    def __init__(self, layer, qkv, z, gated, buffer=None):
        _, width, _ = qkv.shape
        self.layer, self.z, self.gated = layer, z, gated
        self.qkv = qkv.transpose(1, 2)
        heads = layer.num_v_heads
        dim = layer.head_v_dim
        if buffer is None:
            def buffer(name, shape, axis, dt):
                return torch.zeros(shape, dtype=dt, device=qkv.device)
        self.planes = buffer("planes", (3, width, heads, dim), 1, qkv.dtype)
        self.core = buffer("core", (width, heads, dim), 0, qkv.dtype)
        self.state = buffer("state", (1, heads, dim, dim), None, torch.float32)
        self.rstd = buffer("rstd", (width, heads), 0, torch.float32).view(-1)
        self.beta = buffer("beta", (width, heads), 0, torch.float32)
        self.gate = buffer("gate", (width, heads), 0, torch.float32)
        self.offsets = buffer("offsets", (2,), None, torch.int32)
        self.offsets[1:].fill_(width)

    def run(self):
        layer = self.layer
        width, heads, dim = self.core.shape
        channels = heads * dim
        _prefill[(triton.cdiv(width, 16), triton.cdiv(channels, 64), 3)](
            self.qkv, layer.conv1d.weight, self.planes, width, 1, channels,
            *self.qkv.stride(), layer.conv_kernel_size, 16, 64,
        )
        q, k, v = self.planes.unbind(0)
        chunk_gated_delta_rule(q, k, v, g=self.gate, beta=self.beta, cu_seqlens=self.offsets,
                               output_final_state=True, output=self.core, output_state=self.state,
                               use_qk_l2norm_in_kernel=True, backend="flashinfer", gate_domain="log",
                               max_seqlen=width, use_cp=False)
        rows = width * heads
        layer_norm_gated_fwd_kernel[lambda meta: (triton.cdiv(rows, meta["BT"]),)](
            x=self.core, g=self.z, y=self.gated, w=layer.norm.weight, b=None,
            residual=None, residual_out=None, mean=None, rstd=self.rstd, eps=layer.norm.eps,
            T=rows, D=dim, BD=triton.next_power_of_2(dim), NB=triton.cdiv(rows, 65536),
            ACTIVATION=layer.norm.activation, IS_RMS_NORM=True,
        )
