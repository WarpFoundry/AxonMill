"""Cross-request CUDA replay with a per-request native region and shared projection."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import onnx
from onnx import TensorProto as T, helper as h

from .check_dynamic_rows import Projection
from axonmill.compilers.prefix import graph_command
from axonmill.compilers.native_regions import build, replay
from fixtures.native_candidates import square
from axonmill.compilers.strategies import bind_scheduler


def exports(root):
    model = Projection()
    model.weight = torch.nn.Parameter(torch.eye(16, dtype=torch.bfloat16).roll(1, 0))
    x = torch.zeros((3, 16), dtype=torch.bfloat16)
    dynamic = ({0: torch.export.Dim("rows", min=1, max=12)},)
    torch.export.save(torch.export.export(model, (x,), dynamic_shapes=dynamic), root/"input.pt2")
    weight = h.make_tensor("w", T.BFLOAT16, [16, 16], model.weight.flatten().tolist())
    graph = h.make_graph([
        h.make_node("Mul", ["x", "x"], ["p"]),
        h.make_node("Relu", ["p"], ["a"]),
        h.make_node("Gemm", ["a", "w"], ["y"], transB=1)],
        "dynamic", [h.make_tensor_value_info("x", T.BFLOAT16, ["rows", 16])],
        [h.make_tensor_value_info("y", T.BFLOAT16, ["rows", 16])], [weight])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)]), root/"input.onnx")
    return model


def check(host, library, root):
    model = exports(root)
    lengths, counts = [1, 12, 3, 8, 5, 3], [3, 16, 1, 33, 2, 17]
    cases, expected = [], {}
    for i, (n, count) in enumerate(zip(lengths, counts, strict=True)):
        x = -torch.eye(16, dtype=torch.bfloat16)[:n].roll(i, 1)
        x[:, -1] = .5
        cases.append(dict(values=x.flatten().tolist(), iterations=count))
        for _ in range(count):
            x = model(x)
        expected[str(i)] = dict(shape=list(x.shape), values=x.flatten().tolist())
    packet = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", trace=True, input=case))+"\n"
                     for i, case in enumerate(cases))
    results = dict(lengths=lengths, iterations=counts)
    for fmt in ("pt2", "onnx"):
        base, target = root/fmt, root/(fmt+"-native")
        subprocess.run([*graph_command(host), root/("input."+fmt), base, "--row-range", "1", "12",
                        "--batch-size", "4", "--max-iterations", "33"], check=True, timeout=120,
                       stdout=subprocess.DEVNULL)
        bind_scheduler(base, "round-robin")
        report = build(host, base, target, library, None, cases, providers=[square])
        if report["checked_iterations"] != sorted(set(counts)) or report["checked_stream_turns"] != [1, 16]:
            raise ValueError("incorrect iteration receipt")
        for folder in (base, target):
            data = subprocess.check_output([host, "run", folder/"deploy.json"], text=True, input=packet,
                                           env=dict(os.environ, MUXRT_MEASURE_WORKER_STEPS="bindings",
                                                    MUXRT_POLICY="round-robin"), timeout=90)
            rows = list(map(json.loads, data.splitlines()))
            if len(rows) != len(cases) or {r["id"]: r["ok"] for r in rows} != expected:
                raise ValueError("matrix response identity mismatch")
            borrowed = peak = 0
            for row in rows:
                i = int(row["id"])
                if len(row["trace"]) != counts[i]:
                    raise ValueError("incorrect step count")
                for j, step in enumerate(row["trace"]):
                    ops = step["resources"]["operators"]
                    if ops[0].get("borrowed_state") != ("carry" if j else None):
                        raise ValueError("unexpected carry binding")
                    borrowed += int(j > 0)
                    peak = max(peak, ops[-1].get("projection_requests", 1))
            if peak < 2:
                raise ValueError("no concurrent projection")
            results[folder.name] = dict(exact=len(rows), borrowed=borrowed, peak_projection_requests=peak)
    for invalid in (None, 0, True, 34):
        case = dict(values=cases[0]["values"])
        if invalid is not None:
            case["iterations"] = invalid
        try:
            replay(host, target, [cases[0], case])
        except (ValueError, subprocess.CalledProcessError):
            continue
        raise ValueError("invalid iteration count accepted")
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp)), indent=2))
