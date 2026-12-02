"""Apply the Qwen3.5 RMS kernel using graph-stable short-block staging buffers."""

from types import MethodType

import torch
import triton

from .norm import _affine, _rms


def bind(model, max_tokens, reduction):
    count = 0
    for norm in model.modules():
        if type(norm).__name__ != "Qwen3_5RMSNorm" or "forward" in vars(norm):
            continue
        gain = (norm.weight.detach().float() + 1).contiguous()
        staged = {}

        def forward(self, hidden, gain=gain, staged=staged, original=norm.forward):
            if hidden.shape[1] > max_tokens:
                return original(hidden)
            if hidden.shape not in staged:
                inv_shape = hidden.shape[:-1]
                staged[hidden.shape] = (hidden.new_empty(hidden.shape), hidden.new_empty(hidden.shape),
                                        hidden.new_empty(inv_shape, dtype=torch.float32))
            source, output, inv = staged[hidden.shape]
            source.copy_(hidden)
            width = hidden.shape[-1]
            grid = (hidden.numel() // width,)
            if reduction:
                _rms[grid](source, gain, output, width, self.eps,
                           triton.next_power_of_2(width), enable_fp_fusion=False)
            else:
                inv.copy_(torch.rsqrt(hidden.float().pow(2).mean(-1) + self.eps))
                _affine[grid](source, inv, gain, output, width,
                              triton.next_power_of_2(width), enable_fp_fusion=False)
            # Eager outputs can be retained by another scheduled request.
            return output if torch.cuda.is_current_stream_capturing() else output.clone()

        norm.forward = MethodType(forward, norm)
        count += 1
    if not count:
        raise ValueError("expected unmodified Qwen3.5 unit-offset RMSNorm layers")
    return count
