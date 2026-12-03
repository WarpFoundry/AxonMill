"""Greedy parallel refinement of DFlash proposals with a package-owned XPress head."""
from pathlib import Path

import torch
from torch.nn import functional as F


class XPressRefiner:
    def __init__(self, weights, passes, candidates):
        self.weights = weights
        self.passes = passes
        self.candidates = candidates
        if passes < 1 or not 0 <= candidates <= weights["w2.weight"].shape[0] or candidates == 1:
            raise ValueError("invalid XPress pass count or candidate count")
        self.mix = weights["mix.L"].tril()

    def propose(self, hidden, logits, anchor, previous, forks):
        w = self.weights
        span = hidden.shape[1]
        if logits.shape[1] != span - 1 or span > self.mix.shape[1]:
            raise ValueError("invalid XPress proposal shape")
        mean = hidden.mean(1, keepdim=True)
        context = torch.cat((F.linear(hidden, w["down_h.weight"]),
                             F.linear(mean, w["down_g.weight"]).expand(-1, span, -1)), -1)
        if self.candidates:
            scores, ids = logits.topk(self.candidates, dim=-1)
            readout = F.embedding(ids, w["w2.weight"])
        else:
            scores, ids, readout = logits, None, None
        choice = logits.argmax(-1)
        for _ in range(self.passes):
            preceding = torch.cat((previous, anchor, choice[:, :-1]), dim=1)
            state = F.linear(torch.cat((context, F.embedding(preceding, w["w1.weight"])), -1), w["in_proj.weight"])
            mixed = torch.bmm(self.mix[:, :span, :span], state.permute(2, 1, 0)).permute(2, 1, 0)
            state = state + mixed
            feed = F.silu(F.linear(state, w["mlp.gate_proj.weight"])) * F.linear(state, w["mlp.up_proj.weight"])
            latent = (state + F.linear(feed, w["mlp.down_proj.weight"]))[:, 1:]
            if readout is None:
                refined = scores + F.linear(latent, w["w2.weight"])
            else:
                bias = torch.matmul(readout, latent.unsqueeze(-1)).squeeze(-1)
                refined = scores + bias
            indices = refined.argmax(-1, keepdim=True)
            choice = indices.squeeze(-1) if ids is None else ids.gather(-1, indices).squeeze(-1)
        alternate = None
        if forks:
            rest = refined[:, :forks].clone()
            rest.scatter_(-1, indices[:, :forks], float("-inf"))
            second = rest.argmax(-1, keepdim=True)
            alternate = second.squeeze(-1) if ids is None else ids[:, :forks].gather(-1, second).squeeze(-1)
        return choice, alternate


class ProjectedRefiner:
    """Keep full-vocabulary draft scores inside the optional CUDA graph."""

    def __init__(self, refiner, project, block_size, capture):
        self.refiner, self.project = refiner, project
        self.block_size, self.capture = block_size, capture
        self.graph = None

    def _run(self, hidden, anchor, previous, forks):
        logits = self.project(hidden[:, 1:])
        return self.refiner.propose(hidden, logits, anchor, previous, forks)

    def __call__(self, hidden, anchor, previous, forks):
        args = (hidden, anchor, previous)
        if not self.capture or not hidden.is_cuda or hidden.shape[1] != self.block_size:
            return self._run(*args, forks)
        if self.graph is None:
            self.forks = forks
            self.inputs = tuple(x.contiguous().clone() for x in args)
            stream = torch.cuda.Stream(device=hidden.device)
            stream.wait_stream(torch.cuda.current_stream(hidden.device))
            with torch.cuda.stream(stream):
                self._run(*self.inputs, forks)
            torch.cuda.current_stream(hidden.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.outputs = self._run(*self.inputs, forks)
            self.graph = graph
        if forks != self.forks:
            return self._run(*args, forks)
        for dest, value in zip(self.inputs, args):
            dest.copy_(value)
        self.graph.replay()
        return self.outputs


def load(checkpoint, config, device, dtype, passes=None, candidates=None):
    from safetensors import safe_open

    weights = {}
    for shard in sorted(Path(checkpoint).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.startswith("xpress_head."):
                    weights[key.removeprefix("xpress_head.")] = reader.get_tensor(key).to(device=device, dtype=dtype)
    expected = {"w1.weight", "w2.weight", "down_h.weight", "down_g.weight", "in_proj.weight", "mix.L",
                "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}
    if not expected <= weights.keys() or weights["mix.L"].shape[1:] != (config["block_size"],) * 2:
        raise ValueError("incomplete or incompatible XPress head")
    return XPressRefiner(weights, config["xpress_num_passes"] if passes is None else passes,
                         config.get("xpress_topc", 0) if candidates is None else candidates)
