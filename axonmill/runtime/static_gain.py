"""Prepare immutable Qwen3.5 RMS gains once when the MTP package loads."""
from types import MethodType


def bind(module):
    def forward(norm, x):
        return (norm._norm(x.float()) * norm._axon_rms_gain).to(x.dtype)

    for layer in module.modules():
        if type(layer).__name__ == "Qwen3_5RMSNorm" and "forward" not in vars(layer):
            layer.register_buffer("_axon_rms_gain", 1.0 + layer.weight.detach().float(), persistent=False)
            layer.forward = MethodType(forward, layer)
