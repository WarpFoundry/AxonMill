"""Optional W8A8 proposal projections for a packed EAGLE3 head."""

from hashlib import file_digest
from pathlib import Path

import torch
from safetensors import safe_open

from .int8_decode import Projection, library


GROUPS = {
    "fc": ("fc",),
    "midlayer.self_attn.packed_projections": tuple("midlayer.self_attn." + s for s in ("q_proj", "k_proj", "v_proj")),
    "midlayer.self_attn.o_proj": ("midlayer.self_attn.o_proj",),
    "midlayer.mlp.gate_up": ("midlayer.mlp.gate_proj", "midlayer.mlp.up_proj"),
    "midlayer.mlp.down_proj": ("midlayer.mlp.down_proj",),
    "lm_head": ("lm_head",),
}


def bind(head, root):
    root = Path(root)
    lib = library(root / "libint8_decode.so")
    device = head.lm_head.weight.device
    arch = "sm_%d%d" % torch.cuda.get_device_capability(device)
    with safe_open(root / "eagle3-int8.safetensors", framework="pt", device=str(device)) as handle:
        meta = handle.metadata() or {}
        if meta.get("format") != "eagle3-w8a8-v1" or meta.get("architecture") != arch:
            raise ValueError("EAGLE3 INT8 artifact format or GPU architecture mismatch")
        with (root / "draft" / "model.safetensors").open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != meta.get("source_sha256"):
                raise ValueError("INT8 pack belongs to a different EAGLE3 draft")
        for name in GROUPS:
            module = head.get_submodule(name)
            if type(module) is not torch.nn.Linear or module.bias is not None:
                raise ValueError(f"expected a bias-free draft projection at {name}")
            codes = handle.get_tensor(name + ".codes")
            scales = handle.get_tensor(name + ".scales")
            module.forward = Projection(lib, module, module.weight, packed=(codes, scales))
