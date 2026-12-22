"""Compare variable-row BF16 exports and native replacements on an installed host."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import onnx
from onnx import TensorProto as T, helper as h
import torch

from axonmill.compilers.prefix import graph_command
from axonmill.compilers.native_regions import build, replay
from fixtures.native_candidates import square


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[1, 0, 2, 1], [0, 1, -1, 2]], dtype=torch.bfloat16))

    def forward(self, x):
        return torch.nn.functional.linear(torch.relu(x*x), self.weight)


def exports(root):
    model = Projection()
    x = torch.zeros((3, 4), dtype=torch.bfloat16)
    dim = torch.export.Dim("rows", min=1, max=8)
    torch.export.save(torch.export.export(model, (x,), dynamic_shapes=({0: dim},)), root/"input.pt2")
    weight = h.make_tensor("w", T.BFLOAT16, [2, 4], model.weight.flatten().tolist())
    graph = h.make_graph([
        h.make_node("Mul", ["x", "x"], ["p"]),
        h.make_node("Relu", ["p"], ["a"]),
        h.make_node("Gemm", ["a", "w"], ["y"], transB=1)],
        "dynamic", [h.make_tensor_value_info("x", T.BFLOAT16, ["rows", 4])],
        [h.make_tensor_value_info("y", T.BFLOAT16, ["rows", 2])], [weight])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)]), root/"input.onnx")
    return model


def check(host, library, root):
    model = exports(root)
    sizes = [8, 1, 5, 2, 7, 3, 4, 6, 1]
    inputs = [(torch.arange(n*4).reshape(n, 4)%9-4).bfloat16() for n in sizes]
    cases = [dict(values=x.flatten().tolist()) for x in inputs]
    expected = [dict(shape=[len(x), 2], values=model(x).flatten().tolist()) for x in inputs]
    receipts = {}
    for fmt in ("onnx", "pt2"):
        base = root/fmt
        source = root/("input."+fmt)
        subprocess.run([*graph_command(host), source, base, "--row-range", "1", "8"], check=True)
        if json.loads(replay(host, base, cases)) != expected:
            raise ValueError("incorrect dynamic graph")
        target = root/("candidate-"+fmt)
        receipts[fmt] = build(host, base, target, library, None, cases, providers=[square])
        if json.loads(replay(host, target, cases)) != expected:
            raise ValueError("incorrect dynamic native graph")
        for count in (0, 7, 36):
            req = dict(id="0", model="graph", task="forward", input=dict(values=[0]*count))
            run = subprocess.run([host, "stream", target/"deploy.json"], text=True, capture_output=True,
                                 input=json.dumps(req)+"\n", timeout=30)
            if not run.returncode or "outside graph row range" not in run.stderr:
                raise ValueError("invalid extent not rejected")
    if receipts["onnx"] != receipts["pt2"]:
        raise ValueError("different graph deployments")
    if receipts["onnx"]["checked_rows"] != list(range(1, 9)):
        raise ValueError("missing row coverage")
    return dict(rows=sizes, rejected_value_counts=[0, 7, 36], receipt=receipts["onnx"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp)), indent=2))
