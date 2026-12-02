"""Install the measured singleton recurrent graph schedule."""

from pathlib import Path
import shutil

from ..source import digest


def apply(root, stage):
    if not (root / "text_prefill.py").is_file() or not (root / "gdn_conv_norm.py").is_file():
        raise ValueError("expected a whole-prefix graph and normalized Q/K")
    if (not stage["widths"] or any(w <= 0 or w % 32 for w in stage["widths"])
            or stage["tile"] != 64):
        raise ValueError("unsupported recurrent graph capacity or consumer tile")
    runtime = Path(__file__).parents[1] / "runtime"
    if (digest(runtime / "recurrent_vtiles.py") != stage["kernel_sha256"]
            or digest(root / "text_prefill.py") != stage["graph_sha256"]):
        raise ValueError("the selected recurrent adapter has changed")
    shutil.copyfile(runtime / "recurrent_vtiles.py", root / "recurrent_vtiles.py")
    return [dict(module="recurrent_vtiles", **{k: stage[k] for k in ("widths", "heads", "sms", "tile", "flashinfer")})]
