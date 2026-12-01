"""Package row tiling for an existing native FP8 MLP."""

from pathlib import Path
import shutil


def apply(root, stage):
    rows = stage["rows"]
    if not isinstance(rows, int) or rows < 128 or rows % 128 or not (root / "mxfp8.py").is_file():
        raise ValueError("tiled MLP requires an aligned tile size and native MXFP8")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/tiled_mlp.py", root / "tiled_mlp.py")
    return [dict(module="tiled_mlp", rows=rows)]
