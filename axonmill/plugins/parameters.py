"""Resolve transformable parameter names using the pinned model architecture."""

import json


def parameter_names(root):
    import torch
    from transformers import AutoConfig

    from ..runtime.model import load_class

    source = json.loads((root / "source.json").read_text())
    cls = load_class(root, source)
    custom = bool(source.get("custom_loader"))
    config = AutoConfig.from_pretrained(
        root / "checkpoint", local_files_only=True, trust_remote_code=custom
    )
    with torch.device("meta"):
        model = (
            cls.from_config(config, trust_remote_code=True) if custom else cls(config)
        )
    return {name for name, _ in model.named_parameters(remove_duplicate=False)}
