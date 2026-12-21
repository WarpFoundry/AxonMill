"""Direct two-library bindings for equivalent Torch and ONNX exports."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import onnx
from onnx import helper as h, TensorProto as T
import torch

from axonmill.compilers.direct_calls import build
from axonmill.compilers.native_regions import sha
from .check_direct_calls import bindings


def paired(suffix):
    first, = bindings(suffix)
    yield dict(first, slot=0)
    yield dict(first, slot=1, name="outer" if suffix == ".pt2" else "Outer", operation="demo.surround")


def check(root, host, first, second, cases):
    subprocess.run([sys.executable, "-I", "-c", """
import sys, torch
lib = torch.library.Library("demo", "FRAGMENT")
for name in ("square", "outer"):
    lib.define(name+"(Tensor x) -> Tensor")
    lib.impl(name, lambda x: torch.empty_like(x), "Meta")
class Model(torch.nn.Module):
    def forward(self, x):
        y = torch.ops.demo.outer.default(x)
        z = torch.ops.demo.square.default(y)
        return torch.ops.demo.outer.default(z) + x
x = torch.arange(8).reshape(2, 4).bfloat16()
torch.export.save(torch.export.export(Model(), (x,)), sys.argv[1])
""", root/"dual.pt2"], check=True)
    x, y = [h.make_tensor_value_info(name, T.BFLOAT16, [2, 4]) for name in ("x", "y")]
    graph = h.make_graph([h.make_node("Outer", ["x"], ["a"], domain="demo"),
                          h.make_node("Square", ["a"], ["b"], domain="demo"),
                          h.make_node("Outer", ["b"], ["c"], domain="demo"),
                          h.make_node("Add", ["c", "x"], ["y"])], "dual", [x], [y])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("demo", 1)]),
              root/"dual.onnx")
    expected = []
    for case in cases:
        x = torch.tensor(case["values"]).bfloat16()
        expected.append(dict(shape=[2, 4], values=(x.square().square().square()+x).tolist()))
    results = {}
    for fmt in ("onnx", "pt2"):
        folder = root/fmt
        results[fmt] = build(host, root/("dual."+fmt), folder, first, [paired], cases, expected, extra=[second])
        results[fmt]["files"] = {p.name: sha(p) for p in sorted((folder/"package").iterdir())}
    if results["onnx"]["files"] != results["pt2"]["files"]:
        raise ValueError("different library assignments")
    return results


if __name__ == "__main__":
    host, first, second, cases = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(tmp), host, first, second, json.loads(cases.read_bytes())), indent=2))
