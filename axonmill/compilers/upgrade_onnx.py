"""Inline explicitly registered ONNX functions after checking reference examples."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import checker, helper, inliner, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

from .operators import OperatorRegistry
from .strategies import load


def _reference(domain, name, function):
    def run(self, *args, **attrs):
        return (function(*args, **attrs),)
    return type(name, (OpRun,), {"op_domain": domain, "_run": run})


def _flat(nodes):
    for node in nodes:
        if node.overload or any(a.type in (a.GRAPH, a.GRAPHS) for a in node.attribute):
            raise ValueError("expected flat graph without overloads")
        yield node


def _examples(graph, folders):
    if not folders or not graph.input:
        raise ValueError("provide at least one input example")
    for folder in folders:
        feeds = {}
        for i, spec in enumerate(graph.input):
            tensor = onnx.load_tensor(folder / f"input_{i}.pb")
            array = numpy_helper.to_array(tensor)
            typ = spec.type.tensor_type
            if (tensor.data_type != typ.elem_type or not typ.HasField("shape")
                    or any(not d.HasField("dim_value") for d in typ.shape.dim)
                    or array.shape != tuple(d.dim_value for d in typ.shape.dim)):
                raise ValueError(f"bad example shape or dtype for {spec.name}")
            feeds[spec.name] = array
        yield feeds


def upgrade(source, destination, *, providers, examples):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    entries = OperatorRegistry().extend(providers).onnx_rules
    model = onnx.load(source, load_external_data=False)
    if (model.functions or model.training_info or model.graph.sparse_initializer
            or any(t.external_data for t in model.graph.initializer)):
        raise ValueError("expected self-contained inference graph without local functions")
    versions = {op.domain: op.version for op in model.opset_import}
    if len(versions) != len(model.opset_import) or "" not in versions:
        raise ValueError("missing or ambiguous opset")
    standard = versions[""]
    calls = Counter()
    outputs = [value.name for value in model.graph.output]
    for node in _flat(model.graph.node):
        if node.domain:
            key = node.domain, node.op_type, versions.get(node.domain)
            if key not in entries or len(node.output) != 1 or not node.output[0]:
                raise ValueError(f"unsupported custom call {key}")
            calls[key] += 1
            outputs.append(node.output[0])
    if not calls:
        raise ValueError("no custom calls to migrate")
    checker.check_model(model)
    references, functions = [], []
    for key in calls:
        domain, name, _ = key
        reference, build = entries[key]
        body = build(standard)
        if (not isinstance(body, onnx.FunctionProto) or body.domain != domain or body.name != name
                or body.overload or len(body.output) != 1 or not body.node
                or [(v.domain, v.version) for v in body.opset_import] != [("", standard)]
                or any(n.domain for n in _flat(body.node))):
            raise ValueError(f"invalid standard decomposition for {key}")
        checker.check_function(body)
        if any(len(n.input) != len(body.input) or not all(n.input) for n in model.graph.node
               if (n.domain, n.op_type) == (domain, name)):
            raise ValueError(f"wrong input count for {key}")
        references.append(_reference(domain, name, reference))
        functions.append(body)

    # Compare call boundaries too. A later operation can mask a wrong decomposition.
    outputs = list(dict.fromkeys(outputs))
    original = ReferenceEvaluator(model, new_ops=references)
    model.functions.extend(functions)
    expanded = inliner.inline_local_functions(model)
    if expanded.functions or any(n.domain for n in _flat(expanded.graph.node)):
        raise ValueError("unresolved custom operations")
    del expanded.opset_import[:]
    expanded.opset_import.append(helper.make_opsetid("", standard))
    checker.check_model(expanded, full_check=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        path = Path(work)/"standard.onnx"
        onnx.save(expanded, path)
        final = ReferenceEvaluator(onnx.load(path))
        count = 0
        for feeds in _examples(model.graph, tuple(examples)):
            expected = original.run(outputs, {k: v.copy() for k, v in feeds.items()})
            actual = final.run(outputs, feeds)
            for name, a, b in zip(outputs, actual, expected, strict=True):
                np.testing.assert_array_equal(a, b, strict=True, err_msg=f"mismatch at {name}")
            count += 1
        os.link(path, destination)
    return dict(replaced={f"{d}::{n}@{v}": count for (d, n, v), count in calls.items()},
                examples=count, example_equal=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--provider", action="append", required=True, metavar="MODULE:FUNCTION")
    parser.add_argument("--example", action="append", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(upgrade(args.source, args.destination, providers=map(load, args.provider),
                             examples=args.example), indent=2))
