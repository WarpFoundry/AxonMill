"""Seal measured four-tap convolution schedules on an existing normalized QKV path."""

from pathlib import Path
import shutil


def apply(root, stage):
    if not (root / "gdn_conv_norm.py").is_file():
        raise ValueError("register convolution requires normalized prefill inputs")
    routes = stage["routes"]
    if not routes:
        raise ValueError("expected a measured register convolution route")
    for row in routes:
        streams, channels, steps, warps, flip = row["tile"]
        if (row["batch"] < 1 or not 1 <= row["min_length"] <= row["max_length"]
                or streams not in (2, 4, 8, 16) or channels not in (128, 256, 512)
                or steps not in (2, 4, 8) or warps not in (4, 8) or type(flip) is not bool):
            raise ValueError("invalid convolution shape or register tile")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/stream_conv.py", root / "stream_conv.py")
    return [dict(module="stream_conv", routes=routes)]
