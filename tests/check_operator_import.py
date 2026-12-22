"""Run both custom-call migrations against an installed CUDA graph builder."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from axonmill.compilers.prefix import graph_command
from .test_upgrade_onnx import fixture, provider


def register(registry):
    provider(registry)
    registry.torch("demo::square", "Tensor x", torch.square, lambda x: torch.relu(x*x))


def check(host, root):
    fixture(root)
    subprocess.run([sys.executable, "-I", "-c", """
import sys, torch
lib = torch.library.Library("demo", "FRAGMENT")
lib.define("square(Tensor x) -> Tensor")
lib.impl("square", lambda x: torch.empty_like(x), "Meta")
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(1, 9).reshape(2, 4).bfloat16())
    def forward(self, x):
        return torch.ops.demo.square.default(torch.ops.demo.square.default(x)) * self.weight
x = torch.arange(8).reshape(2, 4).bfloat16()
torch.export.save(torch.export.export(Model(), (x,)), sys.argv[1])
""", root/"input.pt2"], check=True)
    samples = [list(range(-4, 4)), list(range(8)), [-8, 2, -1, 0, 4, 3, 5, -6]]
    data = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", input=dict(values=x)))+"\n"
                   for i, x in enumerate(samples))
    weight = torch.arange(1, 9).bfloat16()
    expected = [(torch.tensor(x).bfloat16().square().square()*weight).tolist() for x in samples]
    reports = {}
    for fmt, frontend in (("onnx", "onnx"), ("pt2", "torch")):
        destination = root/("standard."+fmt)
        cmd = [sys.executable, "-B", "-m", "axonmill.compilers.upgrade_"+frontend,
               root/("input."+fmt), destination, "--provider", "tests.check_operator_import:register"]
        if fmt == "onnx":
            cmd.extend(["--example", root/"0", "--example", root/"1"])
        report = json.loads(subprocess.check_output(cmd))
        folder = root/fmt
        subprocess.run([*graph_command(host), destination, folder], check=True, stdout=sys.stderr)
        if (folder/"package/weights.bin").stat().st_size < 16:
            raise ValueError("missing BF16 weights")
        report["package"] = {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                             for file in (folder/"package").iterdir()}
        for mode in ("run", "stream"):
            command = [host, mode, folder/"deploy.json"] + (["--reuse"] if mode == "stream" else [])
            rows = list(map(json.loads, subprocess.check_output(command, input=data, text=True).splitlines()))
            if mode == "run":
                rows.sort(key=lambda r: int(r["id"]))
            if [r["ok"] for r in rows] != [dict(shape=[2, 4], values=x) for x in expected]:
                raise ValueError(f"{fmt} {mode} output mismatch")
            report[mode] = len(rows)
        reports[fmt] = report
    if reports["onnx"]["package"] != reports["pt2"]["package"]:
        raise ValueError("different runtime packages")
    return reports


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(sys.argv[1]).resolve(strict=True), Path(tmp)), indent=2))
