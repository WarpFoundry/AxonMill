"""Pack down projections straight from the supplied BF16 checkpoint before FP8 transforms."""

from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

from .nvfp4_overlay import build_library
from ..source import digest
from ..runtime.nvfp4 import pack


def apply(root, stage):
    if "source_manifest_sha256" in stage and digest(root / "source.json") != stage["source_manifest_sha256"]:
        raise ValueError("calibrated down projections were selected for a different source")
    pack_weight = pack
    if stage.get("fit_block_scales"):
        from ..compilers.nvfp4_scales import pack_fitted
        pack_weight = pack_fitted
    parameters = {}
    names = []
    selected = stage.get("names")
    for shard in sorted((root / "checkpoint").glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if not key.startswith(stage["prefix"]) or not key.endswith(".mlp.down_proj.weight"):
                    continue
                name = key.removesuffix(".down_proj.weight")
                if selected is not None and name not in selected:
                    continue
                names.append(name)
                for field, data in pack_weight(reader.get_tensor(key)).items():
                    parameters[name + "." + field] = data
    if not names or (selected is not None and set(names) != set(selected)):
        raise ValueError("requested original BF16 down projections were not found")
    if stage["gain"] <= 0 or stage["minimum_rows"] < 512:
        raise ValueError("wide prefill requires a positive activation gain and at least 512 rows")
    save_file(parameters, str(root / "down_nvfp4.safetensors"))
    build_library(root)
    for file in ("nvfp4_down.py", "blockscaled_matmul.py"):
        shutil.copyfile(Path(__file__).parents[1] / "runtime" / file, root / file)
    return [dict(module="nvfp4_down", names=names, gain=stage["gain"], minimum_rows=stage["minimum_rows"])]
