"""Compare partial split-half RoPE on native token streams and both graph inputs."""
import argparse
from pathlib import Path
import tempfile

import torch
from axonmill.compilers.decoder_attention import rotary
from axonmill.compilers.standard_onnx import Writer
from axonmill.compilers.prefix import compile_plan, verify_import
from .check_generation import run
from .check_recurrence import interleave
from .frontends import torch_graph, onnx_graph


class Rotation(torch.nn.Module):
    def __init__(self, width=8, span=4):
        super().__init__()
        self.width = width
        rng = torch.Generator().manual_seed(75)
        self.register_buffer("table", torch.randn(2*width, 2*width, generator=rng).bfloat16())
        angle = torch.randn(49, span//2, generator=rng).repeat(1, 2)
        self.register_buffer("cos", angle.cos().bfloat16())
        self.register_buffer("sin", angle.sin().bfloat16())

    def forward(self, ids):
        x = torch.nn.functional.embedding(ids, self.table)
        return rotary(x, self.cos, self.sin, self.width)

    def reference(self, ids):
        heads = self.table[ids].reshape(len(ids), -1, self.width)
        span = self.cos.size(1)
        left, right = heads[..., :span].chunk(2, -1)
        result = heads.clone()
        result[..., :span] = (heads[..., :span] * self.cos[:len(ids), None] +
                              torch.cat((-right, left), -1) * self.sin[:len(ids), None])
        return result.flatten(1)


def sources(model, root):
    program = torch.export.export(model, (torch.arange(49) % 16,))
    torch.export.save(program, root/"decoder.pt2")
    Writer(program).save(root/"decoder.onnx")
    return torch_graph(root/"decoder.pt2"), onnx_graph(root/"decoder.onnx")


def check(host, worker, root, model):
    pt, on = sources(model, root)
    assert pt.identity() == on.identity()
    cases = [([4, 1, 7], 33), ([1], 16), ([7, 4, 1], 33), ((torch.arange(34) % 16).tolist(), 16)]
    expected = []
    for prompt, count in cases:
        tokens = prompt.copy()
        for _ in range(count):
            logits = model.reference(torch.tensor(tokens))
            tokens.append(int(logits[-1].argmax()))
        expected.append((tokens[len(prompt):], logits.float()))
    for name, graph in (("torch", pt), ("onnx", on)):
        base, dest = root/(name+"-base"), root/name
        graph.package(base, worker)
        plan = compile_plan(base, greedy=True, prefill_rows=16)
        graph.package(dest, worker, plan=plan, max_sessions=2)
        verify_import(dest, plan, 1, max_sessions=2)
        for limit in (1, 7, 16):
            _, peak, _ = run(host, dest, cases, expected, "append", limit)
            assert peak == 0
            print(name, model.cos.size(1), limit, "max_error", peak, flush=True)
        interleave(host, dest, cases, expected)



@torch.no_grad()
def check_checkpoint(path):
    """Replay every captured split-head prefix with its original Q or K input."""
    from transformers import AutoModelForCausalLM
    from axonmill.compilers.forward_graph import rotate_inputs, static_values
    from axonmill.compilers.export_decoder import Forward
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="eager").eval()
    ids = torch.arange(16)
    program = torch.export.export(Forward(model), (ids,))
    constants = static_values(program)
    pending = {}
    sources = set()
    for node in program.graph.nodes:
        if node.target != torch.ops.aten.cat.default or len(node.args) != 2 or node.args[1] != -1:
            continue
        if len(node.args[0]) != 2 or node.args[0][0].target != torch.ops.aten.add.Tensor:
            continue
        width = node.meta["val"].shape[-1]
        x, c, s = rotate_inputs(node, width)
        sources.add(x.name)
        pending[node.name] = x.name, constants[c][0, 0], constants[s][0, 0], width
    count = len(pending)
    if not count:
        raise ValueError("no partial rotations")
    actual = {}

    class Observer(torch.fx.Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if node.name in sources:
                actual[node.name] = value
            if node.name in pending:
                name, cos, sin, width = pending.pop(node.name)
                x = actual[name].transpose(1, 2).reshape(len(ids), -1)
                expected = value.transpose(1, 2).reshape(len(ids), -1)
                torch.testing.assert_close(rotary(x, cos, sin, width), expected, rtol=0, atol=0)
            return value

    Observer(program.module()).run(ids)
    if pending:
        raise ValueError("incomplete graph replay")
    print("matched checkpoint rotations", count, flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.checkpoint:
        check_checkpoint(args.checkpoint)
    for width, span in ((8, 4), (8, 6), (8, 8), (256, 64)):
        with tempfile.TemporaryDirectory() as tmp:
            check(args.host.resolve(), args.worker.resolve(), Path(tmp), Rotation(width, span))
