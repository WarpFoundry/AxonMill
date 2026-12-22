"""Migrate dynamic custom calls, then run standard and opaque CUDA deployments."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto as T
import torch

from axonmill.compilers.prefix import graph_command
from axonmill.compilers.native_regions import build, replay, sha
from fixtures.native_candidates import square


def sources(root):
    subprocess.run([sys.executable, "-I", "-c", """
import sys, torch
lib = torch.library.Library("demo", "FRAGMENT")
lib.define("square(Tensor x) -> Tensor")
lib.impl("square", lambda x: torch.empty_like(x), "Meta")
class Model(torch.nn.Module):
    def forward(self, x):
        return torch.ops.demo.square.default(x) + x
x = torch.arange(-6, 6).reshape(3, 4).bfloat16()
dynamic = ({0: torch.export.Dim("rows", min=1, max=8)},)
torch.export.save(torch.export.export(Model(), (x,), dynamic_shapes=dynamic), sys.argv[1])
""", root/"input.pt2"], check=True)
    x, y = [h.make_tensor_value_info(name, T.BFLOAT16, ["rows", 4]) for name in ("x", "y")]
    graph = h.make_graph([h.make_node("Square", ["x"], ["p"], domain="demo"),
                          h.make_node("Add", ["p", "x"], ["y"])], "dynamic", [x], [y])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("demo", 1)]),
              root/"input.onnx")
    for n in (1, 3, 8):
        sample = root/str(n)
        sample.mkdir()
        values = np.arange(-2*n, 2*n).reshape(n, 4)
        tensor = values.astype(h.tensor_dtype_to_np_dtype(T.BFLOAT16))
        onnx.save_tensor(numpy_helper.from_array(tensor), sample/"input_0.pb")
        torch.save(torch.from_numpy(values).bfloat16(), sample/"x.pt")


def examples():
    cases, expected = [], []
    for i, n in enumerate((8, 1, 5, 2, 7, 3, 4, 6, 1)):
        x = ((torch.arange(n*4)+i)%5-2).bfloat16()/4
        count = 1+i%3
        cases.append(dict(values=x.tolist(), iterations=count))
        for _ in range(count):
            x = x.square()+x
        expected.append(dict(shape=[n, 4], values=x.tolist()))
    return cases, expected


def check(host, library, root):
    sources(root)
    cases, expected = examples()
    results = {}
    for fmt, frontend in (("onnx", "onnx"), ("pt2", "torch")):
        dest = root/("standard."+fmt)
        cmd = [sys.executable, "-B", "-m", "axonmill.compilers.upgrade_"+frontend, root/("input."+fmt),
               dest, "--provider", "tests.check_operator_import:register", "--row-range", "1", "8"]
        for n in (1, 3, 8):
            folder = root/str(n)
            if fmt == "onnx" or n != 3:
                cmd.extend(["--example", folder if fmt == "onnx" else folder/"x.pt"])
        report = json.loads(subprocess.check_output(cmd, timeout=120))
        invalid = subprocess.run([*graph_command(host), dest, root/"invalid", "--row-range", "1", "9"],
                                 capture_output=True, timeout=120)
        if not invalid.returncode or b"row range exceeds" not in invalid.stderr or (root/"invalid").exists():
            raise ValueError("builder failed to enforce migrated bounds")
        report["widening_rejected"] = True
        base, target = root/fmt, root/(fmt+"-native")
        subprocess.run([*graph_command(host), dest, base, "--row-range", "1", "8",
                        "--max-iterations", "3"], check=True, timeout=120, stdout=subprocess.DEVNULL)
        build(host, base, target, library, None, cases, providers=[square])
        for folder, label in ((base, "standard"), (target, "native")):
            if json.loads(replay(host, folder, cases)) != expected:
                raise ValueError("CUDA outputs differ from reference")
            report[label] = dict(exact=len(cases), package={p.name: sha(p) for p in (folder/"package").iterdir()})
        results[fmt] = report
    for label in ("standard", "native"):
        if results["pt2"][label] != results["onnx"][label]:
            raise ValueError("packages differ")
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp)), indent=2))
