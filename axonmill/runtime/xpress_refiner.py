"""Greedy parallel refinement of DFlash proposals with a package-owned XPress head."""
from pathlib import Path

import torch
from torch.nn import functional as F


class XPressRefiner:
    def __init__(self, weights, passes, candidates, continuation_length=0):
        self.weights = weights
        self.passes = passes
        self.candidates = candidates
        if passes < 1 or not 0 <= candidates <= weights["w2.weight"].shape[0] or candidates == 1:
            raise ValueError("invalid XPress pass count or candidate count")
        self.continuation_length = continuation_length
        self.mix = weights["mix.L"].tril()

    def propose(self, hidden, logits, anchor, previous, forks, *, workspace=None):
        w = self.weights
        span = hidden.shape[1]
        if logits.shape[1] != span - 1 or span > self.mix.shape[1]:
            raise ValueError("invalid XPress proposal shape")
        mean = hidden.mean(1, keepdim=True)
        context = torch.cat((F.linear(hidden, w["down_h.weight"]),
                             F.linear(mean, w["down_g.weight"]).expand(-1, span, -1)), -1)
        if self.candidates:
            scores, ids = logits.topk(self.candidates, dim=-1) if workspace is None else workspace.top(logits)
            readout = F.embedding(ids, w["w2.weight"])
        else:
            scores, ids, readout = logits, None, None
        choice = logits.argmax(-1)
        def project_state(tokens, ctx):
            length = ctx.shape[1]
            preceding = torch.cat((previous, anchor, tokens[:, :-1]), dim=1)
            state = F.linear(torch.cat((ctx, F.embedding(preceding, w["w1.weight"])), -1), w["in_proj.weight"])
            mixed = torch.bmm(self.mix[:, :length, :length], state.permute(2, 1, 0)).permute(2, 1, 0)
            state = state + mixed
            feed = F.silu(F.linear(state, w["mlp.gate_proj.weight"])) * F.linear(state, w["mlp.up_proj.weight"])
            return (state + F.linear(feed, w["mlp.down_proj.weight"]))[:, 1:]

        def advance(tokens, ctx, base, matrix):
            latent = project_state(tokens, ctx)
            bias = F.linear(latent, w["w2.weight"]) if matrix is None else torch.matmul(matrix, latent.unsqueeze(-1)).squeeze(-1)
            return base + bias

        def select(indices, candidates):
            return indices.squeeze(-1) if candidates is None else candidates.gather(-1, indices).squeeze(-1)

        if workspace is not None:
            for _ in range(self.passes):
                choice = workspace.step(readout, project_state(choice, context))
            return choice, None

        for _ in range(self.passes):
            refined = advance(choice, context, scores, readout)
            indices = refined.argmax(-1, keepdim=True)
            choice = select(indices, ids)
        alternate = None
        if forks:
            chain = self.continuation_length
            if chain and (chain != forks or chain >= span):
                raise ValueError("the target tree and conditioned draft path must have the same length")
            roots = 1 if chain else forks
            rest = refined[:, :roots].clone()
            rest.scatter_(-1, indices[:, :roots], float("-inf"))
            alternate = select(rest.argmax(-1, keepdim=True), None if ids is None else ids[:, :roots])
            if chain > 1:
                # The causal mixer propagates the pinned first token by at least one position per pass.
                root = alternate
                alternate = torch.cat((root, choice[:, 1:chain]), dim=1)
                candidates = None if ids is None else ids[:, :chain]
                matrix = None if readout is None else readout[:, :chain]
                for _ in range(min(self.passes, chain - 1)):
                    branch = advance(alternate, context[:, :chain + 1], scores[:, :chain], matrix)
                    updated = select(branch.argmax(-1, keepdim=True), candidates)
                    alternate = torch.cat((root, updated[:, 1:]), dim=1)
        return choice, alternate


class ProjectedRefiner:
    """Keep full-vocabulary draft scores inside the optional CUDA graph."""

    def __init__(self, refiner, project, block_size, capture):
        self.refiner, self.project = refiner, project
        self.block_size, self.capture = block_size, capture
        self.graph = None

    def _run(self, hidden, anchor, previous, forks, workspace=None):
        logits = self.project(hidden[:, 1:])
        if workspace is not None and logits.dtype == workspace.base.dtype:
            return self.refiner.propose(hidden, logits, anchor, previous, forks, workspace=workspace)
        return self.refiner.propose(hidden, logits, anchor, previous, forks)

    def __call__(self, hidden, anchor, previous, forks):
        args = (hidden, anchor, previous)
        if not self.capture or not hidden.is_cuda or hidden.shape[1] != self.block_size:
            return self._run(*args, forks)
        if self.graph is None:
            self.forks = forks
            self.inputs = tuple(x.contiguous().clone() for x in args)
            workspace = None
            if (not forks and type(self.refiner) is XPressRefiner and hidden.dtype == torch.bfloat16
                    and 1 < self.refiner.candidates <= 2048):
                from .xpress_choices import GatheredChoice
                workspace = GatheredChoice(hidden, self.refiner.candidates)
            stream = torch.cuda.Stream(device=hidden.device)
            stream.wait_stream(torch.cuda.current_stream(hidden.device))
            with torch.cuda.stream(stream):
                self._run(*self.inputs, forks, workspace)
            torch.cuda.current_stream(hidden.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.outputs = self._run(*self.inputs, forks, workspace)
            self.workspace = workspace
            self.graph = graph
        if forks != self.forks:
            return self._run(*args, forks)
        for dest, value in zip(self.inputs, args):
            dest.copy_(value)
        self.graph.replay()
        return self.outputs


def load(checkpoint, config, device, dtype, passes=None, candidates=None, continuation_length=0):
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
                         config.get("xpress_topc", 0) if candidates is None else candidates, continuation_length)
