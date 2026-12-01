"""Load prepacked weights and execute torchao's registered linear dispatch."""

from importlib.metadata import version
import torch


def bind(model, root, stage):
    import torchao  # noqa: F401 -- registers the tensor implementations and safe globals

    if version("torchao") != stage["torchao_version"]:
        raise ValueError(f"package requires torchao {stage['torchao_version']}")
    for name, file in stage["modules"].items():
        layer = model.get_submodule(name)
        weight = torch.load(
            root / "torchao" / file, map_location=layer.weight.device, weights_only=True
        )
        if not isinstance(layer, torch.nn.Linear) or weight.shape != layer.weight.shape:
            raise ValueError(f"packed weight disagrees with {name}")
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    return dict(
        operator="torchao-weight-only",
        bits=stage["bits"],
        layers=len(stage["modules"]),
        version=stage["torchao_version"],
    )
