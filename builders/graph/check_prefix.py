"""Compare prefix execution with full recomputation for each source and length."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch

from .check import replay
from .frontends import torch_graph, onnx_graph


def forged_package(graph, data, destination, worker, plan):
    """Simulate a producer that recomputes both digests after corrupting weights."""
    from .ir import _digest, _package

    ir = graph.logical_graph()
    forged = dict(plan, graph_sha256=_digest(ir), weights_sha256=hashlib.sha256(data).hexdigest())
    _package(ir, graph.sources, (data,), destination, worker, forged, 1)


class Block(torch.nn.Module):
    def __init__(self, masking, length, width):
        super().__init__()
        if masking != "none":
            bias = -1. if masking == "finite" else -torch.inf
            self.register_buffer("mask", torch.triu(torch.full((length, length), bias, dtype=torch.bfloat16), 1))
            if masking == "window":
                positions = torch.arange(length)
                self.mask.masked_fill_(positions[:, None]-positions[None, :] >= 4, -torch.inf)
        self.register_buffer("projection", torch.randn(width, width).bfloat16()/8)

    def forward(self, x):
        q = x @ self.projection
        scores = q @ x.t()
        if hasattr(self, "mask"):
            scores = scores + self.mask
        return torch.softmax(scores, dim=-1) @ x + torch.relu(q)


def reference(module, x):
    # Re-evaluate the original model at the requested length. Crop only its
    # constant attention bias. No interpreter or planner is shared with CUDA.
    def crop(name, value):
        return value[:len(x), :len(x)] if name.endswith(".mask") else value
    weights = {key: crop(key, value) for key, value in module.named_buffers()}
    return torch.func.functional_call(module, weights, (x,)).float()


def check_work(trace, graph, proof, append):
    views = getattr(proof, "key_views", {})
    indices = [i for i in range(len(graph.nodes)) if f"n{i}" not in views]
    for pos, step in enumerate(trace):
        records = step["resources"]["operators"]
        for i, record in zip(indices, records, strict=True):
            node, axis = graph.nodes[i], proof.axes[i]
            count = 1 if append else pos+1
            m, n = node["shape"]
            extent = {"keys": (m, count), "rows": (count, n)}.get(axis, (count, pos+1))
            assert record["node"] == i and (record["rows"], record["columns"]) == extent
            size = (m if axis == "keys" else n) if append else m*n
            assert record["storage_bytes"] == size*2
            paged = append and node["op"] == "matmul" and (node["args"][1] in proof.history or node["args"][1] in views)
            assert record["rhs_pages"] == (pos//16+1 if paged else 0)


def fixture(graph, masking):
    # Known two-block test vectors. Do not infer dependencies here.
    block = ["rows", "keys", "scores"] + (["bias"] if masking != "none" else [])
    block += ["probability", "rows", "rows", "rows"]
    stable = masking in ("strict", "window")
    return dict(version=1, **graph.identity(), axes=["rows"] + block*2,
                history=["n0", "n10", "n16", "n2", "n8"] if stable else [],
                fallback=None if stable else "test replay")


def check_case(host, worker, root, masking, length, width, optimizer):
    module = torch.nn.Sequential(Block(masking, length, width), Block(masking, length, width))
    x = torch.randn(length, width).bfloat16()
    pt, on = root/"source.pt2", root/"source.onnx"
    torch.export.save(torch.export.export(module, (x,)), pt)
    torch.onnx.export(module, (x,), on, opset_version=17, dynamo=False)
    graphs = {"torch": torch_graph(pt), "onnx": onnx_graph(on)}
    inputs = [x[:i] for i in range(1, length+1)] + [torch.randn_like(x)[:3]]
    expected = [reference(module, values) for values in inputs]
    stable = masking in ("strict", "window")
    assert torch.equal(expected[0], expected[length-1][:1]) == stable
    gold, peak, work = None, 0., {}
    for source, graph in graphs.items():
        expected_plan = fixture(graph, masking)
        for change in (dict(version=2), dict(graph_sha256="wrong"), dict(weights_sha256="wrong"),
                       dict(axes=[]), dict(history=["n999"])):
            try:
                graph.package(root/"invalid", worker, plan={**expected_plan, **change})
            except ValueError:
                assert not (root/"invalid").exists()
            else:
                raise AssertionError(change)
        if optimizer:
            base = root/f"{source}-base"
            graph.package(base, worker)
        for mode in ("prefix", "replay"):
            folder = root/f"{source}-{mode}"
            plan = dict(expected_plan)
            if mode == "replay":
                plan.update(history=[], fallback="forced replay")
            if optimizer:
                path = root/f"{source}-{mode}.json"
                subprocess.run([sys.executable, "-I", optimizer, base, path] +
                               (["--replay"] if mode == "replay" else []), check=True)
                plan = json.loads(path.read_text())
                assert plan["axes"] == expected_plan["axes"]
                use_views = stable and mode == "prefix"
                assert plan.get("key_views", {}) == ({"n2": "n0", "n10": "n8"} if use_views else {})
                assert plan["history"] == (["n0", "n16", "n8"] if use_views else [])
                assert (plan["fallback"] is None) == (stable and mode == "prefix")
            proof = SimpleNamespace(**plan)
            if mode == "prefix":
                automatic = proof
            graph.package(folder, worker, plan=plan)
            phase = "append" if mode == "prefix" and stable else "replay"
            def observe(trace):
                check_work(trace, graph, proof, phase == "append")
                if len(trace) == length:
                    # Compare one attention layer and the largest RHS page count, per request.
                    score = proof.axes.index("scores")
                    samples = [{op["node"]: op for op in s["resources"]["operators"]} for s in trace]
                    summary = dict(rows=sum(t[score]["rows"] for t in samples),
                                   cells=sum(t[score]["rows"]*t[score]["columns"] for t in samples),
                                   score_bytes=samples[0][score]["storage_bytes"],
                                   max_rhs_pages=max(op["rhs_pages"] for t in samples for op in t.values()),
                                   operator_calls=len(samples[0])*len(samples))
                    assert work.setdefault(phase, summary) == summary

            out, error = replay(host, folder, inputs, expected, True, phase, observe)
            if gold is None:
                gold = out
            assert out == gold, (source, mode)
            peak = max(error, peak)
        if stable:
            folder = root/f"{source}-prefix"
            manifest = folder/"package"/"muxrt_model.json"
            original = manifest.read_text()
            package = json.loads(original)
            prefix = package["targets"]["cuda"]["worker_options"]["graph"]["prefix"]
            if optimizer:
                prefix["key_views"]["n10"] = "n0"  # same extent, different producer
                manifest.write_text(json.dumps(package))
                try:
                    replay(host, folder, inputs[:1], expected[:1], False)
                except AssertionError as exc:
                    assert "invalid key view source" in str(exc), exc
                else:
                    raise AssertionError("accepted false key alias")
                prefix["key_views"]["n10"] = "n8"
            del prefix["page_rows"]
            manifest.write_text(json.dumps(package))
            try:
                replay(host, folder, inputs[:1], expected[:1], False)
            except AssertionError as exc:
                assert "regenerate prefix package" in str(exc), exc
            else:
                raise AssertionError("accepted incompatible history layout")
            manifest.write_text(original)
            # Keep the plan and its metadata identical. Change one future
            # position in a packed causal mask from -inf to finite zero.
            weights = folder/"package"/"weights.bin"
            data = bytearray(weights.read_bytes())
            bias = next(n for n, kind in zip(graph.nodes, proof.axes, strict=True) if kind == "bias")
            mask = next(arg for arg in bias["args"] if arg in graph.constants)
            offset = graph.constants[mask]["offset"] + 2
            if masking == "window":
                # Corrupt different visible entries at a page boundary.
                row = graph.constants[mask]["offset"] + 2*length*16
                for bits in (0xff80, 0x7f80, 0x7fc1):
                    changed = bytearray(data)
                    entries = 17 if bits == 0xff80 else 1
                    start = row + (17-entries)*2
                    changed[start:row+34] = bits.to_bytes(2, "little")*entries
                    invalid = root/f"{source}-bad-{bits}"
                    try:
                        forged_package(graph, changed, invalid, worker, vars(automatic))
                    except ValueError as exc:
                        assert "unproven causal mask" in str(exc) and not invalid.exists(), exc
                    else:
                        raise AssertionError("accepted invalid visible mask row")
            assert data[offset:offset+2] == b"\x80\xff"
            data[offset:offset+2] = bytes(2)
            weights.write_bytes(data)
            try:
                replay(host, folder, inputs[:1], expected[:1], False)
            except AssertionError as exc:
                assert "unproven causal mask" in str(exc), exc
            else:
                raise AssertionError("accepted false causal proof")
            # Refresh the artifact hash as a faulty external producer could.
            # The CPU inspector must still prove the values before publication.
            invalid = root/f"{source}-bad-mask"
            try:
                forged_package(graph, data, invalid, worker, vars(automatic))
            except ValueError as exc:
                assert "unproven causal mask" in str(exc) and not invalid.exists(), exc
            else:
                raise AssertionError("inspector accepted false causal proof")
    print(json.dumps(dict(mask=masking, capacity=length, width=width, error=peak,
                          states=sorted(automatic.history), fallback=automatic.fallback, work=work)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--optimizer", type=Path, help="optional external Python plan generator")
    args = parser.parse_args()
    torch.manual_seed(83)
    torch.set_num_threads(1)
    for mask, length, width in [("strict", 6, 8), ("finite", 6, 6), ("none", 6, 8),
                                 ("strict", 35, 8), ("window", 35, 8)]:
        with tempfile.TemporaryDirectory() as work:
            check_case(args.host, args.worker, Path(work), mask, length, width, args.optimizer)


if __name__ == "__main__":
    main()
