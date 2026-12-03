"""Apply supported decoder RMS kernels using graph-stable short-block staging buffers."""

from types import MethodType

import torch
import triton

from .norm import _affine, _rms


def bind(model, max_tokens, reduction, *, classes=("Qwen3_5RMSNorm",)):
    count = 0
    for norm in model.modules():
        name = type(norm).__name__
        if name not in classes or "forward" in vars(norm):
            continue
        if name == "Qwen3_5RMSNorm":
            gain, eps, round_first = (norm.weight.detach().float() + 1).contiguous(), norm.eps, False
        elif name in ("Qwen3RMSNorm", "LlamaRMSNorm"):
            gain, eps, round_first = norm.weight.detach().contiguous(), norm.variance_epsilon, True
        else:
            raise ValueError(f"unsupported RMS normalization {name}")
        staged = {}

        def forward(self, hidden, gain=gain, eps=eps, round_first=round_first, staged=staged, original=norm.forward):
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
                _rms[grid](source, gain, output, width, eps,
                           triton.next_power_of_2(width), ROUND_BEFORE_GAIN=round_first, enable_fp_fusion=False)
            else:
                inv.copy_(torch.rsqrt(hidden.float().pow(2).mean(-1) + eps))
                _affine[grid](source, inv, gain, output, width,
                              triton.next_power_of_2(width), ROUND_BEFORE_GAIN=round_first, enable_fp_fusion=False)
            # Eager outputs can be retained by another scheduled request.
            return output if torch.cuda.is_current_stream_capturing() else output.clone()

        norm.forward = MethodType(forward, norm)
        count += 1
    if not count:
        raise ValueError("expected unmodified RMSNorm layers matching the package configuration")
    return count
