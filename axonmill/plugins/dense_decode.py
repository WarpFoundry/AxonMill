"""Build a target-specific cooperative decode kernel into the MuxRT package."""

import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parents[1]


def apply(root, stage):
    import torch

    cfg = json.loads((root / "checkpoint/config.json").read_text())
    if cfg.get("architectures") != ["Qwen3ForCausalLM"]:
        raise ValueError("dense decode requires the Qwen3 causal LM layout")
    fields = dict(
        HIDDEN="hidden_size",
        HEADS="num_attention_heads",
        KV_HEADS="num_key_value_heads",
        DIM="head_dim",
        LAYERS="num_hidden_layers",
        INTERMEDIATE="intermediate_size",
        VOCAB="vocab_size",
    )
    dims = {key: int(cfg[field]) for key, field in fields.items()}
    if min(dims.values()) < 1 or dims["DIM"] % 2 or dims["HEADS"] % dims["KV_HEADS"]:
        raise ValueError("unsupported rotary or grouped-query dimensions")
    sm = "sm_%d%d" % torch.cuda.get_device_capability()
    subprocess.run(
        [
            Path(os.environ["CUDA_HOME"]) / "bin/nvcc",
            "-O3",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-arch=" + sm,
            "--fmad=false",
            *(f"-D{k}={v}" for k, v in dims.items()),
            HERE / "compilers/dense_decode.cu",
            "-o",
            root / "libdense_decode.so",
        ],
        check=True,
    )
    shutil.copyfile(HERE / "runtime/dense_decode.py", root / "dense_decode.py")
    return [dict(module="dense_decode", phase="decode", sm=sm, dims=dims)]
