"""Re-export trusted legacy .pt2 captures using ordinary PyTorch operators."""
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
from .operators import OperatorRegistry, checked_rows, row_bounds


def rules(providers):
    """Collect explicit, trusted pure single-output decompositions."""
    register = OperatorRegistry()
    for namespace, fn, args in (
        ("muxrt", rms, "Tensor x, Tensor weight, float eps"),
        ("muxrt", group_rms, "Tensor x, Tensor weight, float eps"),
        ("muxrt", rotary, "Tensor x, Tensor cos, Tensor sin"),
        ("muxrt", causal_gqa, "Tensor q, Tensor k, Tensor v, int width"),
        ("denoise", attention, "Tensor q, Tensor k, Tensor v"),
    ):
        register(f"{namespace}::{fn.__name__}", args, fn, fn)
    return register.extend(providers).torch_rules


def _checked(reference, decompose):
    def check_call(*args, **kwargs):
        expected = reference(*args, **kwargs)
        torch.testing.assert_close(decompose(*args, **kwargs), expected, rtol=0, atol=0)
        return expected
    return check_call


def _matrix(program, bounds):
    names = [s.arg.name for s in program.graph_signature.input_specs if s.kind.name == "USER_INPUT"]
    if len(names) != 1:
        raise ValueError("expected one matrix input")
    x = next(n for n in program.graph.nodes if n.name == names[0]).meta["val"]
    output = next(n for n in program.graph.nodes if n.op == "output")
    result, = torch.utils._pytree.tree_leaves(output.args)
    y = result.meta["val"]
    for value in (x, y):
        if (value.dtype != torch.bfloat16 or value.ndim != 2 or type(value.shape[1]) is not int
                or not isinstance(value.shape[0], torch.SymInt)):
            raise ValueError("expected symbolic BF16 matrices")
    symbol = x.shape[0].node.expr
    limits = program.range_constraints.get(symbol)
    if (not symbol.is_Symbol or symbol != y.shape[0].node.expr or limits is None
            or bounds[0] < limits.lower or bounds[1] > limits.upper):
        raise ValueError("row range outside shared Torch constraints")
    return x.shape[1], y.shape[1]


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
        functions[f"{namespace}.{name}.default"] = _checked(expected, decompose) if reference and expected is not decompose else decompose
    program = torch.export.load(source)
    replaced = Counter()
    for node in program.graph.nodes:
        name = str(node.target)
        if node.op == "call_function" and name in functions:
            node.target = functions[name]
            replaced[name] += 1
    program.graph_module.recompile()
    return program, dict(replaced)


def upgrade(source, destination, *, providers=(), examples=(), row_range=None):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    entries = rules(providers)
    program, replaced = load_capture(source, entries=entries, reference=True)
    if not replaced:
        raise ValueError("no legacy calls to migrate")
    if (row_range is None and program.range_constraints) or program.example_inputs is None:
        raise ValueError("expected static shapes and saved example inputs")
    if [s.kind.name for s in program.graph_signature.output_specs] != ["USER_OUTPUT"]:
        raise ValueError("expected one immutable output")
    args, kwargs = program.example_inputs
    samples = [(args, kwargs)]
    dynamic, extra = None, {}
    if row_range is not None:
        low, high = row_bounds(row_range)
        shape = _matrix(program, row_range)
        if len(args) != 1 or kwargs or not low <= args[0].shape[0] <= high:
            raise ValueError("expected one positional example inside the requested range")
        dynamic = ({0: torch.export.Dim("rows", min=low, max=high)},)
        for tensor in examples:
            if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16
                    or tensor.ndim != 2 or tensor.shape[1] != shape[0] or not low <= tensor.shape[0] <= high):
                raise ValueError("invalid dynamic matrix example")
            samples.append(((tensor,), {}))
        extra["checked_rows"] = checked_rows(row_range, (a[0].shape[0] for a, _ in samples))
        extra["examples"] = len(samples)
    elif examples:
        raise ValueError("additional examples require --row-range")
    module = program.module()
    with torch.no_grad(), tempfile.TemporaryDirectory(dir=destination.parent) as work:
        expected = [module(*a, **kw) for a, kw in samples]
        if providers:
            # Release the reference model before loading the transformed graph.
            del module, program
            program, calls = load_capture(source, entries=entries)
            if calls != replaced:
                raise ValueError("custom calls changed during migration")
            module = program.module()
        current = torch.export.export(module, args, kwargs, dynamic_shapes=dynamic, strict=False)
        for node in current.graph.nodes:
            if (node.op == "call_function" and node.target is not operator.getitem
                    and not str(node.target).startswith("aten.")):
                raise ValueError(f"unsupported re-exported operation {node.target}")
        path = Path(work)/"standard.pt2"
        torch.export.save(current, path)
        final = torch.export.load(path)
        if row_range and _matrix(final, row_range) != shape:
            raise ValueError("matrix signature changed during migration")
        result = final.module()
        for (a, kw), reference in zip(samples, expected, strict=True):
            torch.testing.assert_close(result(*a, **kw), reference, rtol=0, atol=0)
        os.link(path, destination)
    return dict(replaced=replaced, example_equal=True, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--provider", action="append", default=[], metavar="MODULE:FUNCTION")
    parser.add_argument("--row-range", nargs=2, type=int)
    parser.add_argument("--example", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(upgrade(args.source, args.destination, providers=list(map(load, args.provider)),
                             examples=[torch.load(p, weights_only=True) for p in args.example],
                             row_range=args.row_range), indent=2))
