"""Exercise both source dialects through one CUDA binary, the service and Rust SDK."""
import argparse
from copy import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from .frontends import torch_graph, onnx_graph
from .ir import Graph, SourceGraph


class Attention(torch.nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.branch = branch
        self.weight = torch.nn.Parameter(torch.randn(8, 8).bfloat16()/8)
        self.register_buffer("mask", torch.triu(torch.full((6, 6), -100., dtype=torch.bfloat16), 1))

    def forward(self, x):
        q = x @ self.weight
        a = torch.softmax((q @ x.t()) + self.mask, dim=-1) @ x
        return a + torch.relu(q) if self.branch else a


class Reference(torch.fx.Interpreter):
    def run_node(self, node):
        value = super().run_node(node)
        if node.op in ("call_function", "placeholder"):
            self.outputs.append(value.detach().float())
        return value


def replay(host, folder, inputs, expected, direct, phase=None, observer=None):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"), MUXRT_POLICY="round-robin")
    env.pop("PYTHONPATH", None)
    if observer:
        env["MUXRT_MEASURE_WORKER_STEPS"] = "1"
    deploy = folder/"deploy.json"
    commands = [[host, "run", deploy]]
    if direct:
        commands.append([host, "stream", deploy, "--reuse"])
    lines = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", trace=bool(phase),
                                    input=dict(values=x.flatten().float().tolist())))+"\n"
                    for i, x in enumerate(inputs))
    outputs = []
    peak = 0.
    for index, cmd in enumerate(commands):
        result = subprocess.run(cmd, input=lines, stdout=subprocess.PIPE, env=env,
                                text=True, check=True, timeout=60)
        rows = list(map(json.loads, result.stdout.splitlines()))
        assert len(rows) == len(expected)
        if index == 0:
            rows.sort(key=lambda r: int(r["id"]))
        for i, (row, ref) in enumerate(zip(rows, expected, strict=True)):
            assert "ok" in row, row
            if phase:
                assert [s["phase"] for s in row["trace"]] == [phase]*len(inputs[i]), row
            if observer:
                observer(row["trace"])
            y = row["ok"]
            actual = torch.tensor(y["values"]).reshape(y["shape"])
            torch.testing.assert_close(actual, ref, atol=0.0078125, rtol=0.01)
            peak = max(peak, (actual-ref).abs().max().item())
            if index == 0:
                outputs.append(y)
            else:
                assert outputs[i] == y
    return outputs, peak


def compare(root, host, worker, branch):
    model = Attention(branch).eval()
    xs = [torch.randn(6, 8).bfloat16() for _ in range(2)]
    pt = root/"forward.pt2"
    on = root/"forward.onnx"
    exported = torch.export.export(model, (xs[0],))
    torch.export.save(exported, pt)
    torch.onnx.export(model, (xs[0],), on, opset_version=17, dynamo=False)
    left, right = torch_graph(pt), onnx_graph(on)
    identity = left.identity()
    assert identity == right.identity()
    reference = Reference(exported.module())
    results = []
    for x in xs:
        reference.outputs = []
        reference.run(x)
        assert len(reference.outputs) == len(left.nodes)
        results.append(reference.outputs)
    # Materialize each intermediate as a terminal output in a separate test
    # package. The production worker needs no debug hooks or extra downloads.
    errors = []
    for i in range(len(left.nodes)):
        partial = copy(left)
        partial.nodes = left.nodes[:i+1]
        folder = root/f"prefix-{i}"
        partial.package(folder, worker)
        outputs, error = replay(host, folder, xs, [y[i] for y in results], i+1 == len(left.nodes))
        errors.append(error)
    other = root/"onnx"
    right.package(other, worker)
    onnx_outputs, _ = replay(host, other, xs, [y[-1] for y in results], True)
    assert outputs == onnx_outputs
    # Host validation alone cannot detect a shape lie in the provider's program.
    manifest = other/"package"/"muxrt_model.json"
    package = json.loads(manifest.read_text())
    package["targets"]["cuda"]["worker_options"]["graph"]["nodes"][-1]["shape"][1] += 1
    manifest.write_text(json.dumps(package))
    try:
        replay(host, other, xs[:1], [results[0][-1]], False)
    except AssertionError as error:
        assert "incorrect output shape" in str(error), error
    else:
        raise AssertionError("accepted inconsistent graph")
    print(json.dumps(dict(branch=branch, nodes=len(errors), max_absolute_errors=errors,
                          weights_sha256=identity["weights_sha256"])))


def standalone(root, host, worker):
    import onnx
    from onnx import helper, TensorProto
    src = root/"independent.onnx"
    def matrix(name):
        return helper.make_tensor_value_info(name, TensorProto.BFLOAT16, [2, 3])
    g = helper.make_graph([helper.make_node("Mul", ["x", "x"], ["y"])],
                          "square", [matrix("x")], [matrix("y")])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, src)
    def build(folder):
        subprocess.run([sys.executable, "-c", """
import sys
sys.modules['torch'] = None
from builders.graph.cli import main
main()
""", src, folder, "--worker", worker], check=True)
    folder = root/"independent"
    build(folder)
    x = torch.arange(-3, 3).float().reshape(2, 3)
    replay(host, folder, [x], [x*x], True)
    weighted = copy(model)
    tensor = helper.make_tensor("w", TensorProto.BFLOAT16, [2, 3], bytes.fromhex("0040")*6, raw=True)
    weighted.graph.initializer.append(tensor)
    weighted.graph.node[0].input[1] = "w"
    onnx.save(weighted, src, save_as_external_data=True, location="scale.bin", size_threshold=0)
    external = root/"external"
    build(external)
    (root/"scale.bin").unlink()
    replay(host, external, [x], [x*2], True)
    model.graph.node[0].op_type = "Sub"
    onnx.save(model, src)
    try:
        onnx_graph(src)
    except ValueError as error:
        assert "unsupported ONNX operation" in str(error)
    else:
        raise AssertionError("accepted unsupported operator")
    print("Standalone ONNX and unsupported operator checks passed")


def gate_check(root, host, worker):
    # The activation precedes the other branch. Folding must extend the
    # lifetime of the activation source through the intervening branch.
    graph = Graph()
    x = torch.linspace(-6, 6, 17*13).view(17, 13).bfloat16()
    data = graph.input("x", list(x.shape))
    activation = graph.emit("nonlinearity", "silu", [data])
    branch = graph.emit("branch", "relu", [data])
    graph.emit("product", "mul", [branch, activation])
    proof = dict(version=1, **graph.identity(), axes=["rows"]*4, fallback=None, history=["n3"])
    inputs = [x[:1], x[:5], x]
    expected = [(torch.relu(t)*torch.nn.functional.silu(t)).float() for t in inputs]
    plain, fused = root/"gate-plain", root/"gate-fused"
    graph.package(plain, worker, plan=proof)
    graph.package(fused, worker, plan=dict(proof, silu_mul={"n3": "n1"}))
    original, _ = replay(host, plain, inputs, expected, True)
    result, _ = replay(host, fused, inputs, expected, True)
    assert original == result
    path = fused/"package"/"muxrt_model.json"
    manifest = json.loads(path.read_text())
    manifest["targets"]["cuda"]["worker_options"]["graph"]["prefix"]["silu_mul"] = {"n3": "n2"}
    path.write_text(json.dumps(manifest))
    try:
        replay(host, fused, inputs[:1], expected[:1], False)
    except AssertionError as error:
        assert "invalid gate dependency" in str(error), error
    else:
        raise AssertionError("worker accepted a ReLU as SiLU")
    graph.emit("reuse", "add", ["n3", activation])
    bad = dict(proof)
    bad.update(graph.identity(), axes=["rows"]*5, history=["n4"], silu_mul={"n3": "n1"})
    try:
        graph.package(root/"bad-gate", worker, plan=bad)
    except ValueError as error:
        assert "invalid gate dependency" in str(error), error
    else:
        raise AssertionError("builder discarded a shared intermediate")
    print("Gate folding, shared-use and worker proof checks passed")


def scratch_reuse(root, host, worker):
    # The large embedding dies after b. The join reuses it and expires
    # before a, leaving a small slot at the top of the free stack.
    graph = Graph()
    table = graph.weight("table", [2, 768], bytes(2*768*2))
    down = graph.weight("down", [16, 768], bytes(16*768*2))
    up = graph.weight("up", [768, 16], bytes(768*16*2))
    x = graph.embedding("x", table, 1024)
    a = graph.emit("a", "linear", [x, down])
    b = graph.emit("b", "linear", [x, down])
    join = graph.emit("join", "add", [a, b])
    narrow = graph.emit("narrow", "add", [join, a])
    wide = graph.emit("wide", "linear", [narrow, up])
    graph.emit("out", "linear", [wide, down])
    folder = root/"slots"
    graph.package(folder, worker)
    info = json.loads((folder/"mapping.json").read_bytes())
    assert sorted(info["scratch_slots"]) == [32768, 32768, 1572864], info
    assert info["workspace_bytes"] == 1638400
    path = folder/"package/muxrt_model.json"
    manifest = json.loads(path.read_bytes())
    budget = manifest["targets"]["cuda"]["session_mib"]
    assert budget["$device"] == 2
    line = json.dumps(dict(id="slots", model="graph", task="forward", input=dict(token_ids=[1]*1024)))
    def submit():
        return json.loads(subprocess.check_output([host, "run", folder/"deploy.json"],
                          input=line+"\n", text=True, timeout=30))
    assert submit()["ok"]["values"] == [0.]*(1024*16)
    budget["$device"] = 1
    path.write_text(json.dumps(manifest))
    assert "invalid execution session reservation" in submit()["error"]
    print("Native slot reuse and rejection of undersized reservations passed")


def rms_boundaries(root, host, worker):
    # Both groups of 32 lanes, vector tails, second iteration and an all-zero row.
    for n in (1, 4, 127, 128, 129, 255, 256, 257, 513, 1020, 1024, 1028):
        graph = Graph()
        x = torch.zeros(3, n, dtype=torch.bfloat16)
        x[1, -1] = 32
        x[2] = torch.arange(n) % 7 - 3
        scale = (torch.arange(n) % 5 + 1).bfloat16()
        data = graph.input("x", list(x.shape))
        weight = graph.weight("scale", [n], scale.view(torch.uint16).numpy().tobytes())
        graph.emit("normalize", "rms", [data, weight], eps=1e-5)
        folder = root/f"rms-{n}"
        graph.package(folder, worker)
        gold = (x.float()*torch.rsqrt(x.float().square().mean(-1, keepdim=True)+1e-5)).bfloat16()*scale
        _, peak = replay(host, folder, [x], [gold.float()], True)
        assert peak == 0, (n, peak)
    print("RMS vector and warp boundaries passed")


def rms_row_stability(root, host, worker):
    # A synthetic row with three BF16 values straddling rounding boundaries
    # when the sum-of-squares tree switches between 32 and 64 lanes.
    i = torch.arange(576)
    row = (((245*i+31) % 997-499)*torch.exp2(((i+245) % 19-10).float())).bfloat16()
    scale = torch.ones_like(row)
    expected = (row.float()*torch.rsqrt(row.float().square().mean()+1e-5)).bfloat16().float()
    baseline = None
    for rows in (1, 8, 15, 16, 32):
        graph = Graph()
        data = graph.input("x", [rows, row.numel()])
        weight = graph.weight("scale", [row.numel()], scale.view(torch.uint16).numpy().tobytes())
        graph.emit("norm", "rms", [data, weight], eps=1e-5)
        folder = root/f"rms-rows-{rows}"
        graph.package(folder, worker)
        results, _ = replay(host, folder, [row.repeat(rows, 1)], [expected.repeat(rows, 1)], True)
        y = torch.tensor(results[0]["values"]).view(rows, -1)
        if baseline is None:
            baseline = y[0]
            bits = baseline[[11, 62, 484]].bfloat16().view(torch.int16)
            assert bits.tolist() == [15289, -18247, 15161], bits
        assert torch.equal(y, baseline.expand_as(y)), rows
    print("RMS rounding is independent of prompt rows")


def aligned_kernels(root, host, worker):
    cases = [(3, w) for w in (48, 64, 128, 192, 256)]
    cases.extend([(19, 48), (24, 256), (1024, 16), (1032, 16)])
    for length, width in cases:
        graph = Graph()
        x = torch.randn(length, width).bfloat16()
        data = graph.input("x", list(x.shape))
        w = torch.eye(width, dtype=torch.bfloat16)
        weight = graph.weight("w", list(w.shape), w.view(torch.uint16).numpy().tobytes())
        q = graph.emit("project", "linear", [data, weight])
        # Uniform scores expose changes to visibility, including partial groups
        # and the shared-memory cutoff for grouped queries.
        zero = torch.zeros_like(w)
        z = graph.weight("zero", list(w.shape), zero.view(torch.uint16).numpy().tobytes())
        k = graph.emit("keys", "linear", [data, z])
        graph.emit("context", "causal_gqa", [data, k, q], width=width)
        folder = root/f"aligned-{length}-{width}"
        graph.package(folder, worker)
        prob = torch.ones(length, length).tril()/torch.arange(1, length+1).view(-1, 1)
        gold = prob.bfloat16() @ x
        replay(host, folder, [x], [gold.float()], True)
    print("Aligned projections and multi-warp attention passed")


def projection_tails(root, host, worker):
    # Dyadic inputs keep all partial sums exact in FP32. Check both sides of
    # the row threshold, partial tiles and unpaired K and output fragments.
    for rows, inputs, outputs in ((31, 64, 32), (32, 48, 64), (33, 128, 96),
                                  (47, 80, 48), (65, 192, 32), (129, 48, 1664)):
        graph = Graph()
        x = torch.randint(-4, 5, (rows, inputs)).bfloat16()/8
        w = torch.randint(-4, 5, (outputs, inputs)).bfloat16()/8
        data = graph.input("x", list(x.shape))
        weight = graph.weight("w", list(w.shape), w.view(torch.uint16).numpy().tobytes())
        graph.emit("project", "linear", [data, weight])
        folder = root/f"projection-{rows}"
        graph.package(folder, worker)
        gold = (x.float() @ w.float().T).bfloat16().float()
        _, peak = replay(host, folder, [x], [gold], True)
        assert peak == 0, (rows, inputs, outputs, peak)
    # Force the wide grid and compare every BF16 result with serial MMA
    # execution on non-exact reductions. No tolerance on the native comparison.
    graph = Graph()
    x = torch.randn(257, 192).bfloat16()/16
    w = torch.randn(1024, 192).bfloat16()/16
    data = graph.input("x", list(x.shape))
    weight = graph.weight("w", list(w.shape), w.view(torch.uint16).numpy().tobytes())
    graph.emit("project", "linear", [data, weight])
    gold = (x.float() @ w.float().T).bfloat16().float()
    full, serial = root/"wide-full", root/"wide-serial"
    graph.package(full, worker)
    graph.package(serial, worker, plan=dict(version=1, **graph.identity(), axes=["rows"]*2,
                                            fallback=None, history=["n1"]))
    wide, _ = replay(host, full, [x], [gold], False)
    single, _ = replay(host, serial, [x], [gold], False)
    assert wide == single
    print("Projection boundaries, partial tiles and serial equivalence passed")


def projection_layouts(root, host, worker):
    # Four-byte alignment permits normal MMA loads while deliberately
    # excluding the sixteen-byte fragment layout from the control.
    rng = torch.Generator().manual_seed(13)
    for rows, inputs, outputs in ((1, 576, 192), (1, 1536, 32), (7, 48, 16),
                                  (8, 1552, 32), (1, 2048, 64), (2, 3072, 1552),
                                  (1, 262144, 16), (129, 192, 1664)):
        x = torch.randn(rows, inputs, generator=rng).bfloat16()/16
        w = torch.randn(outputs, inputs, generator=rng).bfloat16()/16
        expected = (x.float() @ w.float().T).bfloat16().float()
        results = []
        for pad in (True, False):
            graph = Graph()
            data = graph.input("x", list(x.shape))
            if pad:
                graph.weight("padding", [1, 2], bytes(4))
            weight = graph.weight("w", list(w.shape), w.view(torch.uint16).numpy().tobytes())
            # A shared constant must be rearranged at most once.
            left = graph.emit("left", "linear", [data, weight])
            right = graph.emit("right", "linear", [data, weight])
            graph.emit("sum", "add", [left, right])
            folder = root/f"layout-{inputs}-{pad}"
            graph.package(folder, worker)
            offer = json.loads((folder/"mapping.json").read_text())["projection_layouts"]
            assert offer["version"] == 1 and list(offer["weights"]) == [weight]
            item = offer["weights"][weight]
            reason = "address_alignment" if pad else None
            panel = 32*inputs
            staging = min(outputs//16, (8 << 20)//panel)*panel if not pad and panel > 49152 else 0
            assert item.get("staging_bytes", 0) == staging
            assert item.get("reason") == reason
            assert item["paired_gate"] is (reason is None)
            result, _ = replay(host, folder, [x], [expected*2], False)
            results.append(result)
        assert results[0] == results[1], (rows, inputs, outputs)
    print("Packed and row-major projection layouts match")


def paged_attention(root, host, worker):
    # More than eight pages, so at least one warp must revisit the directory.
    # The incomplete final page exercises both the key and value tails.
    width, length = 64, 147
    graph = Graph()
    x = torch.randint(-4, 5, (length, 2*width)).bfloat16()/8
    data = graph.input("x", list(x.shape))
    refs = []
    for i, name in enumerate(("keys", "values")):
        w = torch.eye(2*width, dtype=torch.bfloat16).chunk(2)[i].contiguous()
        weight = graph.weight(name, list(w.shape), w.view(torch.uint16).numpy().tobytes())
        refs.append(graph.emit(name, "linear", [data, weight]))
    graph.emit("context", "causal_gqa", [data, *refs], width=width)
    k, v = x.chunk(2, dim=1)
    scores = (x.view(length, 2, width).transpose(0, 1) @ k.t()) / 8
    scores += torch.full_like(scores, -torch.inf).triu(1)
    gold = (scores.float().softmax(-1).bfloat16() @ v).transpose(0, 1).reshape_as(x)
    original = None
    for phase, history, fallback in (("append", [*refs, "n3"], None), ("replay", [], "forced replay")):
        folder = root/f"paged-{phase}"
        plan = dict(version=1, **graph.identity(), axes=["rows"]*4, history=history, fallback=fallback)
        graph.package(folder, worker, plan=plan)
        result, _ = replay(host, folder, [x], [gold.float()], True)
        if original is not None:
            assert result == original
        original = result
    print("Multi-page grouped attention matches contiguous replay")


def grouped_attention(root, host, worker):
    # Odd feature extent exercises the warp fallback. The aligned checkpoint
    # replay independently covers Tensor Core projections and grouped heads.
    graph = Graph()
    x = torch.randn(5, 9).bfloat16()
    q = graph.input("x", list(x.shape))
    weights = torch.randn(3, 9).bfloat16()
    w = graph.weight("k", list(weights.shape), weights.view(torch.uint16).numpy().tobytes())
    k = graph.emit("project", "linear", [q, w])
    v = graph.emit("activate", "silu", [k])
    for width in (0, 2, 257):
        try:
            graph.emit("bad", "causal_gqa", [q, k, v], width=width)
        except ValueError:
            continue
        raise AssertionError(width)
    graph.emit("attend", "causal_gqa", [q, k, v], width=3)
    folder = root/"grouped"
    graph.package(folder, worker)
    key = x @ weights.t()
    scores = (x.view(5, 3, 3).transpose(0, 1) @ key.t()) * (3**-0.5)
    scores += torch.full_like(scores, -torch.inf).triu(1)
    gold = (scores.softmax(-1) @ torch.nn.functional.silu(key)).transpose(0, 1).reshape_as(x)
    replay(host, folder, [x], [gold.float()], True)
    path = folder/"package"/"muxrt_model.json"
    manifest = json.loads(path.read_text())
    manifest["targets"]["cuda"]["worker_options"]["graph"]["nodes"][-1]["width"] = 2
    path.write_text(json.dumps(manifest))
    try:
        replay(host, folder, [x], [gold.float()], False)
    except AssertionError as exc:
        assert "invalid causal attention" in str(exc), exc
    else:
        raise AssertionError("invalid grouped attention was admitted")
    print("Grouped attention fallback and shape rejection passed")


def slice_check():
    graph = SourceGraph()
    x = graph.input("x", [2, 2])
    reads = []
    def read(index):
        reads.append(index)
        return bytes(range(index, index+8))

    graph.bind("dead", [2, 2], lambda: read(0))
    second = graph.bind("second", [2, 2], lambda: read(8))
    first = graph.bind("first", [2, 2], lambda: read(16))
    graph.emit("unused", "add", [x, "w0"])
    a = graph.emit("a", "matmul", [x, first])
    b = graph.emit("b", "matmul", [a, second])
    y = graph.emit("y", "matmul", [b, first])
    graph.emit("unused_tail", "relu", [y])
    result = graph.finish(y)
    assert not reads
    assert b"".join(result._chunks()) == bytes(range(16, 24)) + bytes(range(8, 16))
    assert reads == [16, 8]
    assert result.sources == {"n0": "x", "n1": "a", "n2": "b", "n3": "y", "w0": "first", "w1": "second"}
    assert result.nodes[-1]["args"] == ["n2", "w0"]
    assert result.constants["w1"]["offset"] == 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    slice_check()
    torch.manual_seed(17)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for branch in (False, True):
            case = root/str(branch)
            case.mkdir()
            compare(case, args.host, args.worker, branch)
        standalone(root, args.host, args.worker)
        grouped_attention(root, args.host, args.worker)
        scratch_reuse(root, args.host, args.worker)
        rms_boundaries(root, args.host, args.worker)
        rms_row_stability(root, args.host, args.worker)
        gate_check(root, args.host, args.worker)
        aligned_kernels(root, args.host, args.worker)
        projection_tails(root, args.host, args.worker)
        projection_layouts(root, args.host, args.worker)
        paged_attention(root, args.host, args.worker)


if __name__ == "__main__":
    main()
