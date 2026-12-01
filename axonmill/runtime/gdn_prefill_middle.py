"""Run a fixed-capacity GDN prefill graph with the request length supplied on device."""

import torch
import triton
from flashinfer.gdn_prefill import chunk_gated_delta_rule

from .gdn_conv_layout import _prefill
from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel


class PrefixRecurrence:
    def __init__(self, layer, qkv, z, gated):
        _, width, _ = qkv.shape
        self.layer, self.z, self.gated = layer, z, gated
        self.qkv = qkv.transpose(1, 2)
        heads = layer.num_v_heads
        dim = layer.head_v_dim
        self.planes = qkv.new_zeros((3, width, heads, dim))
        self.core = torch.zeros_like(self.planes[0])
        self.state = qkv.new_zeros((1, heads, dim, dim), dtype=torch.float32)
        self.rstd = qkv.new_empty((width * heads,), dtype=torch.float32)
        self.beta = qkv.new_zeros((width, heads), dtype=torch.float32)
        self.gate = torch.zeros_like(self.beta)
        self.offsets = torch.tensor([0, width], dtype=torch.int32, device=qkv.device)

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
