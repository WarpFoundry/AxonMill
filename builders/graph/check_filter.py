"""Check causal history with an independent full-sequence convolution and KV reader."""
import argparse
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from axonmill.compilers.prefix import compile_plan
from .check_generation import run
from .ir import Graph


def check_sources(host, worker, root):
    from .check import replay
    from .frontends import onnx_graph, torch_graph
    from .test_filter import Filter, export_onnx

    model = Filter()
    x = (torch.arange(85).reshape(17, 5) % 7 - 3).bfloat16()
    pt, other = root/"filter.pt2", root/"filter.onnx"
    torch.export.save(torch.export.export(model, (x,)), pt)
    export_onnx(other)
    inputs = [x[:n] for n in (1, 3, 4, 16, 17)] + [-x[:2]]
    expected = [model(v).float() for v in inputs]
    for name, graph in (("torch", torch_graph(pt)), ("onnx", onnx_graph(other))):
        base, dest = root/(name+"-base"), root/name
        graph.package(base, worker)
        plan = compile_plan(base, window_history=True)
        assert plan["history_windows"] == {"n0": 4}
        forged = dict(plan, history_windows={"n0": 3})
        try:
            graph.package(root/(name+"-invalid"), worker, plan=forged)
        except ValueError as exc:
            if "history window hides" not in str(exc):
                raise
        else:
            raise AssertionError("native inspector accepted truncated history")
        graph.package(dest, worker, plan=plan)
        _, peak = replay(host, dest, inputs, expected, True, "append")
        assert peak == 0
        print(name, len(inputs), peak, "short window rejected")


def check(host, worker, root):
    torch.set_num_threads(1)
    check_sources(host, worker, root)
    rng = torch.Generator().manual_seed(41)
    graph = Graph()
    width, capacity = 16, 193

    def weight(name, t):
        return graph.weight(name, list(t.shape), t.contiguous().view(torch.uint16).numpy().tobytes())

    table = torch.eye(width, dtype=torch.bfloat16)
    taps = torch.randint(-5, 6, (4, width), generator=rng).bfloat16()
    x = graph.embedding("ids", weight("table", table), capacity)
    projection = graph.emit("copy", "linear", [x, weight("identity", table)])
    filtered = graph.emit("history", "causal_filter", [projection, weight("taps", taps)])
    # Constant zero queries give a uniform attention distribution over the prefix.
    q = graph.emit("query", "linear", [x, weight("zeros", table*0)])
    context = graph.emit("context", "causal_gqa", [q, x, x], width=width)
    graph.emit("logits", "add", [filtered, context])
    base = root/"base"
    graph.package(base, worker)
    cases, expected = [], []
    for length in (1, 3, 16, 17, 65, 129, 178):
        prompt = torch.randint(width, (length,), generator=rng).tolist()
        cases.append((prompt, 16))
        tokens = prompt.copy()
        for step in range(16):
            values = table[tokens].float()
            conv = F.conv1d(F.pad(values.T, (len(taps)-1, 0)), taps.T.float()[:, None],
                            groups=width).T
            weights = torch.ones(len(tokens), len(tokens)).tril()
            attention = (weights/weights.sum(-1, keepdim=True)).bfloat16() @ values.bfloat16()
            logits = (conv.bfloat16()+attention).float()
            tokens.append(int(logits[-1].argmax()))
        expected.append((tokens[length:], logits))

    gold = None
    for mode in ("replay", "paged", "ring"):
        plan = compile_plan(base, force_replay=mode == "replay", greedy=True,
                            ring_history=mode == "ring", prefill_rows=16)
        if mode == "ring":
            assert plan["history_windows"] == {projection: 4}
            assert plan["history_pages"] == {projection: 3}
        dest = root/mode
        graph.package(dest, worker, plan=plan)
        for limit in ([None] if mode == "replay" else [1, 7, 16]):
            samples, peak, _ = run(host, dest, cases, expected,
                                   "replay" if mode == "replay" else "append", limit)
            assert peak == 0 and (gold is None or samples == gold)
            gold = samples
            print(mode, limit, len(cases), peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.host.resolve(), args.worker.resolve(), Path(tmp))
