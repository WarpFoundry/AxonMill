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
from .strategies import load


def rules(providers):
    """Collect explicit, trusted pure single-output decompositions."""
    entries = {}

    def register(name, arguments, reference, decompose):
        namespace, sep, op = name.partition("::")
        if (not sep or not namespace.isidentifier() or not op.isidentifier()
                or namespace in {"aten", "prim", "prims", "quantized"}
                or not callable(reference) or not callable(decompose)):
            raise ValueError(f"invalid custom operation {name}")
        if name in entries:
            raise ValueError(f"duplicate custom operation {name}")
        entries[name] = arguments, reference, decompose

    for namespace, fn, args in (
        ("muxrt", rms, "Tensor x, Tensor weight, float eps"),
        ("muxrt", group_rms, "Tensor x, Tensor weight, float eps"),
        ("muxrt", rotary, "Tensor x, Tensor cos, Tensor sin"),
        ("muxrt", causal_gqa, "Tensor q, Tensor k, Tensor v, int width"),
        ("denoise", attention, "Tensor q, Tensor k, Tensor v"),
    ):
        register(f"{namespace}::{fn.__name__}", args, fn, fn)
    for provider in providers:
        provider(register)
    return entries


def load_capture(source, *, entries=None, reference=False):
    """Resolve trusted schemas while deserializing. Never install kernels."""
    libraries = {}
    functions = {}
    for key, (args, expected, decompose) in (rules(()) if entries is None else entries).items():
        namespace, name = key.split("::")
        if not hasattr(getattr(torch.ops, namespace), name):
            if namespace not in libraries:
                libraries[namespace] = torch.library.Library(namespace, "FRAGMENT")
            libraries[namespace].define(f"{name}({args}) -> Tensor")
        functions[f"{namespace}.{name}.default"] = expected if reference else decompose
    program = torch.export.load(source)
    replaced = Counter()
    for node in program.graph.nodes:
        name = str(node.target)
        if node.op == "call_function" and name in functions:
            node.target = functions[name]
            replaced[name] += 1
    program.graph_module.recompile()
    return program, dict(replaced)


def upgrade(source, destination, *, providers=()):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    entries = rules(providers)
    program, replaced = load_capture(source, entries=entries, reference=True)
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
        if providers:
            # Release the reference model before loading the transformed graph.
            del module, program
            program, calls = load_capture(source, entries=entries)
            if calls != replaced:
                raise ValueError("custom calls changed during migration")
            module = program.module()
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
    parser.add_argument("--provider", action="append", default=[], metavar="MODULE:FUNCTION")
    args = parser.parse_args()
    print(json.dumps(upgrade(args.source, args.destination, providers=list(map(load, args.provider))), indent=2))
