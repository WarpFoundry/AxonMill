"""Issue one FP8 GEMM for related wide projections, keeping the decode layout separate."""

from safetensors.torch import load_file

from .fp8 import FP8Linear


class Joint(FP8Linear):
    def __init__(self, codes, scale, widths):
        super().__init__(codes, scale, "gemv")
        self.widths = widths

    def parts(self, x):
        return self(x).split(self.widths, -1)


def bind(model, root, stage):
    data = load_file(str(root / "joint_prefill.safetensors"), device="cuda")
    for parent, names in stage["groups"].items():
        layer = model.get_submodule(parent)
        ops = [getattr(layer, name) for name in names]
        codes = data[parent + ".codes"]
        widths = [op.out_features for op in ops]
        if any(op.bias is not None or op.in_features != codes.size(1) for op in ops) or sum(widths) != codes.size(0):
            raise ValueError(f"joint projection differs from model at {parent}")
        layer.joint_prefill = Joint(codes, data[parent + ".scale"], widths)
    return dict(operator="joint-prefill-fp8", groups=len(stage["groups"]))
