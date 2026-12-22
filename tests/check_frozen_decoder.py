"""Export a nonperiodic, synthetic BF16 decoder without defining any execution stages."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models

from axonmill.compilers.hybrid_export import delta_filter, gated_gqa, unit_rms
from axonmill.compilers.hybrid_plan import compile_graph, write_onnx


def projection(src, dst):
    return nn.Linear(src, dst, bias=False)


class Layer(nn.Module):
    def __init__(self, recurrent):
        super().__init__()
        self.before = nn.Parameter(torch.zeros(96))
        self.after = nn.Parameter(torch.zeros(96))
        self.gate = projection(96, 176)
        self.up = projection(96, 176)
        self.down = projection(176, 96)
        self.recurrent = recurrent
        if recurrent:
            self.packed = projection(96, 336)
            self.control = projection(96, 3)
            self.beta = projection(96, 3)
            self.mod = projection(96, 144)
            self.kernel = nn.Parameter(torch.randn(336, 1, 5) * 0.2)
            self.bias = nn.Parameter(torch.randn(3))
            self.rate = nn.Parameter(torch.randn(3))
            self.scale = nn.Parameter(torch.ones(48))
            self.output = projection(144, 96)
        else:
            self.query = projection(96, 256)
            self.keys = projection(96, 64)
            self.values = projection(96, 64)
            self.qn = nn.Parameter(torch.zeros(32))
            self.kn = nn.Parameter(torch.zeros(32))
            self.output = projection(128, 96)

    def forward(self, x):
        h = unit_rms(x, self.before, 1e-6)
        if self.recurrent:
            beta = self.beta(h)
            y = delta_filter(self.packed(h), self.mod(h), self.control(h), beta,
                             self.kernel, self.bias, self.rate, self.scale, 32, 1e-6)
        else:
            v = self.values(h)
            y = gated_gqa(self.query(h), self.keys(h), v, self.qn, self.kn, 16, 10000., 1e-6)
        x = x + self.output(y)
        h = unit_rms(x, self.after, 1e-6)
        up = self.up(h)
        return x + self.down(F.silu(self.gate(h)) * up)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(320, 96)
        nn.init.normal_(self.words.weight, std=0.04)
        self.layers = nn.Sequential(*(Layer(c == "D") for c in "AADADDD"))
        self.norm = nn.Parameter(torch.zeros(96))
        self.bfloat16()
        for layer in self.layers:
            if layer.recurrent:
                layer.rate.data = layer.rate.data.float()
                layer.scale.data = layer.scale.data.float()

    def forward(self, ids):
        return F.linear(unit_rms(self.layers(self.words(ids)), self.norm, 1e-6), self.words.weight)


@torch.no_grad()
def build(root):
    root.mkdir()
    torch.manual_seed(137)
    decoder = Decoder().eval()
    save_file(decoder.state_dict(), root/"source.safetensors")
    decoder.load_state_dict(load_file(root/"source.safetensors"))
    vocab = {f"w{i}": i for i in range(317)}
    vocab.update({"<unk>": 317, "<|im_end|>": 318, "<|endoftext|>": 319})
    tokenizer = root/"tokenizer.json"
    Tokenizer(models.WordLevel(vocab, unk_token="<unk>")).save(str(tokenizer))
    axis = torch.export.Dim("tokens", min=1, max=1024)
    program = torch.export.export(decoder, (torch.arange(16),), dynamic_shapes=({0: axis},))
    torch.export.save(program, root/"decoder.pt2")
    write_onnx(program, root/"decoder.onnx")
    for kind in ("pt2", "onnx"):
        compile_graph(root/f"decoder.{kind}", tokenizer, root/kind)
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        if (root/"pt2"/name).read_bytes() != (root/"onnx"/name).read_bytes():
            raise ValueError(f"frontend mismatch for {name}")
    prompts = [torch.randint(0, 317, (n,)).tolist() for n in (1, 3, 15, 16, 17, 33, 128, 257, 511, 512, 513)]
    (root/"prompts.json").write_text(json.dumps(prompts))
    decoder.cuda()
    predictions = []
    top = []
    for prompt in prompts:
        ids = prompt.copy()
        steps = []
        for _ in range(8):
            logits = decoder(torch.tensor(ids, device="cuda"))[-1]
            ids.append(int(logits.argmax()))
            ranking = logits.float().argsort(descending=True, stable=True)[:4]
            steps.append([[int(i), float(logits[i])] for i in ranking])
        predictions.append(ids[len(prompt):])
        top.append(steps)
    (root/"reference.json").write_text(json.dumps(predictions))
    (root/"top.json").write_text(json.dumps(top, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
