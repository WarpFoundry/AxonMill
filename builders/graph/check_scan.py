"""Run two exported decoders against both original graphs and the native worker."""
import argparse
from pathlib import Path
import tempfile

from onnx.reference import ReferenceEvaluator
import torch

from axonmill.compilers.prefix import compile_plan, verify_import
from .check_generation import run
from .frontends import onnx_graph
from .check_recurrence import interleave
from .test_scan import sources, step


def check(host, worker, root):
    model, pt, on = sources(root)
    assert pt.identity() == on.identity()
    exported = torch.export.load(root/"decoder.pt2").module()
    reference = ReferenceEvaluator(str(root/"decoder.onnx"))
    written = ReferenceEvaluator(str(root/"written.onnx"))
    roundtrip = onnx_graph(root/"written.onnx")
    assert pt.identity() == roundtrip.identity()
    cases = [([4, 1, 7], 33), ([1], 16), ([7, 4, 1], 33), ((torch.arange(34) % 16).tolist(), 16)]
    expected = []
    for prompt, count in cases:
        tokens = prompt.copy()
        state = torch.zeros(2, 7, 8)
        for i in range(len(prompt)+count-1):
            q, k, v, a, b = [w[:, tokens[i]] for w in (model.q, model.k, model.v, model.a, model.b)]
            state, result = step(state, (q.view(2, 7), k.view(2, 7), v.view(2, 8), a, b))
            if i+1 >= len(prompt):
                tokens.append(int(result.argmax()))
        # Re-evaluate all positions with the two actual serialized programs.
        inputs = torch.tensor((tokens[:-1]+[0]*49)[:49])
        logits = exported(inputs).float()
        for evaluator in (reference, written):
            other, = evaluator.run(None, {"ids": inputs.numpy()})
            torch.testing.assert_close(logits, torch.from_numpy(other.astype("float32")), atol=0, rtol=0)
        assert logits[len(prompt)-1:len(tokens)-1].argmax(-1).tolist() == tokens[len(prompt):]
        expected.append((tokens[len(prompt):], logits[:len(tokens)-1]))

    for name, graph in (("torch", pt), ("onnx", on), ("roundtrip", roundtrip)):
        base, dest = root/(name+"-base"), root/name
        graph.package(base, worker)
        plan = compile_plan(base, greedy=True, prefill_rows=16)
        graph.package(dest, worker, plan=plan, max_sessions=2)
        verify_import(dest, plan, 1, max_sessions=2)
        for limit in (1, 7, 16):
            _, peak, _ = run(host, dest, cases, expected, "append", limit)
            assert peak == 0
            print(name, limit, "max_error", peak, flush=True)
        interleave(host, dest, cases, expected)
        print(name, "interleaved continuations passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        check(args.host.resolve(), args.worker.resolve(), Path(tmp))
