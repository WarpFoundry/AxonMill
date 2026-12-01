"""Use block-scaled cuBLASLt with the global scale in the GEMM output epilogue."""

from importlib.metadata import version

from safetensors.torch import load_file
import torch
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4


from .blockscaled_matmul import Matmul as BlockscaledMatmul


class Matmul(BlockscaledMatmul):
    def __call__(self, hidden, weights, scales, alpha):
        width = hidden.size(-1)
        blocks, codes = triton_quantize_nvfp4(hidden.reshape(-1, width).contiguous())
        out = hidden.new_empty((*hidden.shape[:-1], weights.size(0)))
        return self.project(codes, weights, blocks, scales, alpha, width, out)


def bind(model, root, stage):
    if list(torch.cuda.get_device_capability()) != stage["sm"]:
        raise ValueError("NVFP4 overlay targets a different device capability")
    if stage.get("torchao", version("torchao")) != version("torchao"):
        raise ValueError("the packaged NVFP4 block layout requires its matching torchao version")
    matmul = Matmul(root / "libnvfp4_matmul.so")
    data = load_file(str(root / "nvfp4_overlay.safetensors"), device="cuda")
    minimum = stage["minimum_rows"]
    for name in stage["names"]:
        layer = model.get_submodule(name)
        codes, scales = data[name + ".codes"], data[name + ".blocks"]
        if not hasattr(layer, "project_encoded") or layer.w.shape != (codes.size(0), 2 * codes.size(1)):
            raise ValueError("NVFP4 overlay shape does not match its FP8 projection")

        transform = None
        if "rotation_seed" in stage:
            from .block_rotation import rotate
            signs = data[name + ".signs"]
            def transform(x, signs=signs):
                return rotate(x, signs)

        def forward(x, original=layer.forward, w=codes, s=scales, alpha=data[name + ".scale"].item(),
                    transform=transform):
            if x.numel() // x.size(-1) < minimum or x.dtype != torch.bfloat16:
                return original(x)
            return matmul(x if transform is None else transform(x), w, s, alpha)

        layer.forward = forward
    return dict(operator="nvfp4-cublaslt-overlay", projections=len(stage["names"]), minimum_rows=minimum)
