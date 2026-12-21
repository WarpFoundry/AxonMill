"""Generate equivalent static exports with standard regions around an opaque call."""
import json
from pathlib import Path
import subprocess
import sys

import onnx
from onnx import helper as h, TensorProto as T
import torch

from axonmill.compilers.direct_calls import build
from .check_direct_calls import bindings


def check(host, root, library, cases):
    subprocess.run([sys.executable, "-I", "-c", """
import sys, torch
lib = torch.library.Library("demo", "FRAGMENT")
lib.define("square(Tensor x) -> Tensor")
lib.impl("square", lambda x: torch.empty_like(x), "Meta")
class Model(torch.nn.Module):
    def forward(self, x):
        y = torch.relu(x*x)
        z = torch.ops.demo.square.default(y)
        return torch.relu(z*z) + x
x = torch.arange(8).reshape(2, 4).bfloat16()
torch.export.save(torch.export.export(Model(), (x,)), sys.argv[1])
""", root/"mixed.pt2"], check=True)
    x, y = [h.make_tensor_value_info(name, T.BFLOAT16, [2, 4]) for name in ("x", "y")]
    graph = h.make_graph([h.make_node("Mul", ["x", "x"], ["a"]),
                          h.make_node("Relu", ["a"], ["b"]),
                          h.make_node("Square", ["b"], ["c"], domain="demo"),
                          h.make_node("Mul", ["c", "c"], ["d"]),
                          h.make_node("Relu", ["d"], ["e"]),
                          h.make_node("Add", ["e", "x"], ["y"])], "mixed", [x], [y])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("demo", 1)]),
              root/"mixed.onnx")
    expected = []
    for case in cases:
        x = torch.tensor(case["values"]).bfloat16()
        expected.append(dict(shape=[2, 4], values=(x.square().square().square()+x).tolist()))
    return {fmt: build(host, root/("mixed."+fmt), root/fmt, library, [bindings], cases, expected)
            for fmt in ("onnx", "pt2")}


if __name__ == "__main__":
    host, root, library, screen = map(Path, sys.argv[1:])
    print(json.dumps(check(host, root, library, json.loads(screen.read_bytes())), indent=2))
