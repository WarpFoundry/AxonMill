"""Check projection choices against fixed logits and exercise restart and invalidation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from .ir import Graph


def exercise(host, worker, optimizer, root, width):
    cache = root/"cache"
    rng = torch.Generator().manual_seed(width)
    table = (torch.randn(width, width, generator=rng)/width**0.5).bfloat16()
    graph = Graph()
    w = graph.weight("table", list(table.shape), table.view(torch.uint16).numpy().tobytes())
    block = 65 if width == 256 else 32
    x = graph.embedding("input", w, 96)
    # Give the gate and plain projection identical M, N, K to expose key collisions.
    gated = width in (128, 192)
    if gated:
        up = graph.weight("up", list(table.shape), table.flip(0).view(torch.uint16).numpy().tobytes())
        left = graph.emit("left", "linear", [x, w])
        right = graph.emit("right", "linear", [x, up])
        x = graph.emit("product", "mul", [graph.emit("gate", "silu", [left]), right])
    graph.emit("scores", "linear", [x, w])
    graph.package(root/"base", worker)
    subprocess.run([sys.executable, "-I", optimizer, root/"base", root/"plan.json",
                    "--greedy", "--all-logits", "--pair-projections", "--prefill-rows", str(block)], check=True)
    plan = json.loads((root/"plan.json").read_text())
    graph.package(root/"trial", worker, plan=plan)

    def run(mode, count=1, deployment="trial", length=block):
        env = dict(os.environ, MUXRT_CACHE=str(cache), MUXRT_GRAPH_TUNING=mode,
                   MUXRT_MEASURE_WORKER_STEPS="1")
        wire = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", trace=True,
                    input=dict(token_ids=list(range(length)), max_new_tokens=2, trace_logits=True)))+"\n"
                    for i in range(count))
        data = subprocess.check_output([host, "run", root/deployment/"deploy.json"], text=True,
                                       env=env, input=wire, timeout=120)
        reports = list(map(json.loads, data.splitlines()))
        assert len(reports) == count
        bindings, outputs = [], []
        for reply in reports:
            ops = [op for step in reply["trace"] for op in step["resources"]["operators"]]
            sites = [op for op in ops if "projection_kernel" in op]
            if gated:
                assert len(sites) == 4
                assert sites[0]["projection_kernel"] == "gated_projection"
                sites = [sites[1], sites[3], sites[2], sites[0]]
            bindings.append(sites)
            outputs.append((reply["ok"], [op["logits"] for op in ops if "logits" in op]))
            assert len(outputs[-1][1]) == length+1 and len(bindings[-1]) == 2+2*gated
        assert all(item == outputs[0] for item in outputs)
        return bindings, outputs[0]

    _, reference = run("off")
    cold, values = run("reuse")
    assert values == reference and all(op["selection"] == "miss" for op in cold[0])
    trials, values = run("calibrate", 36 if width == 256 or gated else 24)
    assert values == reference
    assert {pair[0]["projection_kernel"] for pair in trials} == {"block_projection", "tiled_projection"}
    if width == 256:
        assert {pair[1]["tiles"] for pair in trials} == {4, 8, 16}
        assert {pair[0].get("groups") for pair in trials} == {None, 4, 8}
    else:
        assert len({pair[1]["tiles"] for pair in trials}) == 2
    if gated:
        assert {sites[2]["projection_kernel"] for sites in trials} == {"gated_projection", "split_gate"}
        assert {sites[3]["groups"] for sites in trials} == {1, 2, 4}
    restored, values = run("reuse")
    assert values == reference and all(op["selection"] == "restored" for op in restored[0])
    assert all(len(op["medians_ms"]) == (3 if width == 256 or i == 3 else 2)
               for i, op in enumerate(restored[0]))
    tail, _ = run("reuse", length=17)
    assert "selection" not in tail[0][0] and tail[0][1]["selection"] == "restored"
    if gated:
        assert "selection" not in tail[0][3]
    # A different declared prompt limit changes the package revision.
    graph.package(root/"changed", worker, plan=dict(plan, prefill_rows=48))
    changed, values = run("reuse", deployment="changed", length=48)
    assert all(op["selection"] == "miss" for op in changed[0])
    files = list((cache/"kernel-timings").glob("*.bin"))
    assert len(files) == 2+2*gated
    for path in files:
        path.write_bytes(b"partial")
    corrupt, values = run("reuse")
    assert values == reference and all(op["selection"] == "miss" for op in corrupt[0])
    assert all(path.read_bytes() == b"partial" for path in files)
    print(f"width {width}: exact logits, all variants, restart, tail, revision and damaged records passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "worker", "optimizer"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for width in (64, 128, 192, 256):
            exercise(args.host, args.worker, args.optimizer, Path(tmp)/str(width), width)
