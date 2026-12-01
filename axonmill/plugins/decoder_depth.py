"""Thin homogeneous-width text decoders on disk, retaining layer types and order."""

import json
import re
from safetensors import safe_open
from safetensors.torch import save_file

from .weights import replace_json


def apply(root, stage):
    folder = root / "checkpoint"
    config = json.loads((folder / "config.json").read_text())
    text = config.get("text_config", config)
    if text.get("model_type") != "qwen3_5_text" or text.get("mlp_only_layers"):
        raise ValueError("unverified text decoder layout")
    count = text["num_hidden_layers"]
    keep = stage["keep"]
    if not 1 < keep < count or len(text["layer_types"]) != count:
        raise ValueError("unsupported decoder depth")
    retained = [round(i * (count - 1) / (keep - 1)) for i in range(keep)]
    types = [text["layer_types"][i] for i in retained]
    if set(types) != set(text["layer_types"]):
        raise ValueError("the selection would eliminate an attention family")
    mapping = {old: new for new, old in enumerate(retained)}
    pattern = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..+)$")
    weights = {}
    total = 0
    observed = set()
    for path in sorted(folder.glob("*.safetensors")):
        tensors = {}
        with safe_open(path, framework="pt", device="cpu") as shard:
            meta = shard.metadata()
            for key in shard.keys():
                match = pattern.fullmatch(key)
                if match:
                    old = int(match[2])
                    observed.add(old)
                    if old not in mapping:
                        continue
                    name = f"{match[1]}{mapping[old]}{match[3]}"
                else:
                    name = key
                tensor = shard.get_tensor(key)
                if name in weights:
                    raise ValueError(f"duplicate tensor {name}")
                tensors[name] = tensor
                total += tensor.nbytes
                weights[name] = path.name
        if tensors:
            temp = path.with_suffix(".tmp")
            save_file(tensors, temp, metadata=meta)
            temp.replace(path)
        else:
            path.unlink()
    if observed != set(range(count)):
        raise ValueError("checkpoint layer numbers do not match config")
    index = folder / "model.safetensors.index.json"
    if index.exists():
        replace_json(index, {"metadata": {"total_size": total}, "weight_map": weights})
    text.update(num_hidden_layers=keep, layer_types=types)
    replace_json(folder / "config.json", config)
    (root / "depth.json").write_text(
        json.dumps({"original_layers": count, "retained": retained}) + "\n"
    )
    return []
