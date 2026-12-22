"""Exercise a plain Torch SDPA capture and its standard ONNX peer through installed tools."""
import argparse
from axonmill.compilers.prefix import graph_command
import filecmp
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from torch import nn

from .graph_sessions import exercise
from .check_generation import plain, run
from .check_resume import check_resume


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(64, 64)
        self.key = nn.Linear(64, 32, bias=False)
        self.value = nn.Linear(64, 32, bias=False)
        self.output = nn.Linear(64, 64, bias=False)

    def forward(self, ids):
        x = self.embedding(ids)
        q = x.view(len(ids), 4, 16).transpose(0, 1)
        k = self.key(x).view(len(ids), 2, 16).transpose(0, 1)
        v = self.value(x).view(len(ids), 2, 16).transpose(0, 1)
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.output(x + y.transpose(0, 1).reshape_as(x))


def reference(model, prompt, count):
    tokens = list(prompt)
    logits = []
    for length in range(1, len(prompt)+count):
        row = model(torch.tensor(tokens[:length]))[-1].float()
        logits.append(row)
        if length >= len(prompt):
            tokens.append(int(row.argmax()))
    return tokens[len(prompt):], torch.stack(logits)


@torch.no_grad()
def check(host, tools, root):
    torch.manual_seed(13)
    model = Block().eval().bfloat16()
    ids = torch.arange(48)
    pt, on = root/"decoder.pt2", root/"decoder.onnx"
    torch.export.save(torch.export.export(model, (ids,)), pt)
    subprocess.run([sys.executable, "-B", tools/"standard_onnx.py", pt, on, "--external-data"], check=True)
    cases = [([3, 6, 9], 33), (list(range(33)), 8)]
    expected = [reference(model, *case) for case in cases]
    plan = root/"plan.json"
    gold = None
    concurrent = None
    for source in (pt, on):
        dest = root/source.suffix[1:]
        base = root/(dest.name+"-base")
        subprocess.run([*graph_command(host), source, base], check=True)
        full = plain(host, base, dict(token_ids=ids.tolist()))
        torch.testing.assert_close(torch.tensor(full["ok"]["values"]).reshape(48, 64),
                                   model(ids).float(), atol=0.0078125, rtol=0.01)
        if gold is None:
            subprocess.run([sys.executable, "-I", tools/"prefix.py", base, plan,
                            "--greedy", "--prefill-rows", "48"], check=True)
        subprocess.run([*graph_command(host), source, dest, "--plan", plan], check=True)
        samples, peak, turns = run(host, dest, cases, expected, "append")
        check_resume(host, dest, cases[0][0], expected[0][0], samples[0], capacity=len(ids))
        if gold is not None:
            assert gold == samples
            for name in ("weights.bin", "muxrt_model.json", "worker"):
                assert filecmp.cmp(root/"pt2/package"/name, dest/"package"/name, shallow=False)
        multi = root/(dest.name+"-multi")
        subprocess.run([*graph_command(host), source, multi, "--plan", plan,
                        "--batch-size", "2", "--max-sessions", "3"], check=True)
        report = exercise(host, multi)
        if concurrent is not None:
            assert report["isolated_ids"] == concurrent["isolated_ids"]
            assert report["manifest_sha256"] == concurrent["manifest_sha256"]
            assert report["mapping_sha256"] != concurrent["mapping_sha256"]
        concurrent = report
        gold = samples
        print(source.suffix, "turns", turns, "max absolute logit error", peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("tools", type=Path, help="AxonMill compilers directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.host, args.tools, Path(tmp))
