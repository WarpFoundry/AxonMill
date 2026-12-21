"""Re-export trusted static legacy .pt2 captures using ordinary PyTorch operators."""
import argparse
from collections import Counter
import json
import operator
import os
from pathlib import Path
import tempfile

import torch

from .decoder_attention import causal_gqa, rotary
from .decoder_graph import rms, group_rms
from .spatial import attention


def load_capture(source):
    """Resolve historical names only while deserializing. Never install kernels."""
    libraries = {}
    functions = {}
    for namespace, fn, args in (
        ("muxrt", rms, "Tensor x, Tensor weight, float eps"),
        ("muxrt", group_rms, "Tensor x, Tensor weight, float eps"),
        ("muxrt", rotary, "Tensor x, Tensor cos, Tensor sin"),
        ("muxrt", causal_gqa, "Tensor q, Tensor k, Tensor v, int width"),
        ("denoise", attention, "Tensor q, Tensor k, Tensor v"),
    ):
        if not hasattr(getattr(torch.ops, namespace), fn.__name__):
            if namespace not in libraries:
                libraries[namespace] = torch.library.Library(namespace, "FRAGMENT")
            libraries[namespace].define(f"{fn.__name__}({args}) -> Tensor")
        functions[f"{namespace}.{fn.__name__}.default"] = fn
    program = torch.export.load(source)
    replaced = Counter()
    for node in program.graph.nodes:
        name = str(node.target)
        if node.op == "call_function" and name in functions:
            node.target = functions[name]
            replaced[name] += 1
    program.graph_module.recompile()
    return program, dict(replaced)


def upgrade(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    program, replaced = load_capture(source)
    if not replaced:
        raise ValueError("no legacy calls to migrate")
    if program.range_constraints or program.example_inputs is None:
        raise ValueError("expected static shapes and saved example inputs")
    if [s.kind.name for s in program.graph_signature.output_specs] != ["USER_OUTPUT"]:
        raise ValueError("expected one immutable output")
    args, kwargs = program.example_inputs
    module = program.module()
    with torch.no_grad(), tempfile.TemporaryDirectory(dir=destination.parent) as work:
        expected = module(*args, **kwargs)
        current = torch.export.export(module, args, kwargs, strict=False)
        for node in current.graph.nodes:
            if (node.op == "call_function" and node.target is not operator.getitem
                    and not str(node.target).startswith("aten.")):
                raise ValueError(f"unsupported re-exported operation {node.target}")
        path = Path(work)/"standard.pt2"
        torch.export.save(current, path)
        result = torch.export.load(path).module()(*args, **kwargs)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        os.link(path, destination)
    return dict(replaced=replaced, example_equal=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(upgrade(args.source, args.destination), indent=2))
