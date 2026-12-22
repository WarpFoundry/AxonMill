"""Check installed graph archives on CUDA with fresh, isolated deployment caches."""
import argparse
from axonmill.compilers.prefix import graph_command
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import onnx
from onnx import helper as h, TensorProto
import torch


def export(folder):
    model = torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False), torch.nn.ReLU()).bfloat16().eval()
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(16)*2)
    x = torch.arange(-16, 16, dtype=torch.bfloat16).reshape(2, 16)
    torch.export.save(torch.export.export(model, (x,)), folder/"test.pt2")

    def matrix(name):
        return h.make_tensor_value_info(name, TensorProto.BFLOAT16, [2, 16])

    weight = h.make_tensor("w", TensorProto.BFLOAT16, [16, 16], model[0].weight.flatten().tolist())
    nodes = [h.make_node("Gemm", ["x", "w"], ["z"], transB=1), h.make_node("Relu", ["z"], ["y"])]
    graph = h.make_graph(nodes, "relu", [matrix("x")], [matrix("y")], [weight])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)]), folder/"test.onnx")
    packet = dict(id="0", model="graph", task="forward", input=dict(values=x.flatten().tolist()))
    return json.dumps(packet)+"\n", model(x).flatten().tolist()


def check(install, root):
    bin_dir = root/"bin"
    bin_dir.mkdir()
    for name in ("muxrt", "muxrt-cuda-probe"):
        shutil.copy2(install/"bin"/name, bin_dir/name)
    host = bin_dir/"muxrt"
    formats = ("pt2", "onnx")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        build = Path(tmp)
        shutil.copytree(install/"bin", build/"bin")
        shutil.copytree(install/"libexec/muxrt-graph", build/"libexec/muxrt-graph")
        shutil.copytree(install/"libexec/axonmill", build/"libexec/axonmill")
        packet, expected = export(build)
        for fmt in formats:
            subprocess.run([*graph_command(build/"bin/muxrt"), build/f"test.{fmt}", root/fmt],
                           check=True, timeout=90, cwd=build)

    for fmt in formats:
        for command in ("run", "stream"):
            cache = root/f"cold-{fmt}-{command}"
            env = dict(os.environ, PATH=str(root/"no-path"), MUXRT_CACHE=str(cache),
                       XDG_CACHE_HOME=str(cache), CUDA_CACHE_PATH=str(cache/"cuda"))
            result = subprocess.check_output([host, command, root/fmt/"deploy.json"], input=packet,
                                             cwd=root, env=env, text=True, timeout=60)
            output = json.loads(result)["ok"]
            if output["shape"] != [2, 16] or output["values"] != expected:
                raise ValueError(f"wrong output for {fmt} {command}")
            print(f"{fmt} {command} matched all {len(expected)} BF16 values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("install", type=Path, help="unpacked runtime with matching graph builder")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.install.resolve(), Path(tmp))
