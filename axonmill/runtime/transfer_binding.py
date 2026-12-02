"""Load a fitted transfer recipe from the verified MuxRT release directory."""

import torch
from safetensors.torch import load_file

from .portable.runtime.family_transfer import bind as bind_operators


@torch.inference_mode()
def bind(model, root, stage):
    report = bind_operators(
        model, root / "checkpoint", root / "factors", stage["role"], root
    )
    head = model.get_output_embeddings()
    factors = load_file(
        str(root / "alignment.safetensors"), device=str(head.weight.device)
    )
    down, up = factors["down"], factors["up"]
    if down.shape != up.T.shape or down.size(0) != head.in_features:
        raise ValueError("incompatible fitted vocabulary correction")
    original = head.forward

    def aligned(x):
        xf = x.float()
        return original((xf + (xf @ down) @ up).to(x.dtype))

    head.forward = aligned
    return {
        "role": stage["role"],
        "projection_pairs": len(report["projections"]),
        "model_type": report["plan"]["model_type"],
        "alignment_rank": down.size(1),
        "fixed_block_graph_layers": report["fixed_block_graph_layers"],
        "graph_scope": report["graph_scope"],
    }
