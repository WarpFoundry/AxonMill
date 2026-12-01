"""Install model-side lowerings selected by the search controller."""

from pathlib import Path
import shutil


def apply(root, stage):
    module = stage["kind"]
    if module not in (
        "norm",
        "graphs",
        "projections",
        "conv",
        "attention",
        "grouped",
        "gate_up_region",
    ):
        raise ValueError(f"unknown lowering {module}")
    shutil.copyfile(
        Path(__file__).parents[1] / "runtime" / (module + ".py"),
        root / (module + ".py"),
    )
    return [dict(stage, module=module)]
