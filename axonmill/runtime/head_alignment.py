"""Apply a calibrated residual before both the dense vocabulary head and its decode kernel."""

import hashlib
import json

import torch
from safetensors.torch import load_file


def bind(model, root, stage):
    recipe = json.loads((root / "recipe.json").read_text())
    # The calibration was fitted to the preceding operators in this order.
    binding_index = recipe["bindings"].index(stage)
    stage_index = next(i for i, s in enumerate(recipe["stages"]) if s["plugin"] == "head_alignment")
    parent = dict(stages=recipe["stages"][:stage_index], bindings=recipe["bindings"][:binding_index])
    if hashlib.sha256(json.dumps(parent, indent=2).encode()).hexdigest() != stage["parent_recipe"]:
        raise ValueError("output alignment does not match the preceding inference recipe")
    head = model.get_output_embeddings()
    data = load_file(root / "head_alignment.safetensors", device=str(head.weight.device))
    down, up = data["down"], data["up"]
    if (len(down.shape) != 2 or down.shape != up.T.shape
            or down.size(0) != head.in_features or head.weight.dtype != torch.bfloat16):
        raise ValueError("invalid output alignment dimensions or vocabulary head dtype")
    original = head.forward

    def aligned(hidden):
        x = hidden.float()
        corrected = (x + (x @ down) @ up).to(hidden.dtype)
        return original(corrected)

    head.forward = aligned
    return dict(operator="output-alignment", rank=down.size(1), width=down.size(0))
