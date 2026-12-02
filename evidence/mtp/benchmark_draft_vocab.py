"""Compare the complete BF16 and INT8 MTP vocabulary projections on identical inputs."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from safetensors import safe_open
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from axonmill.runtime.mtp_draft_vocab import load


@torch.inference_mode()
def benchmark(checkpoint, tensor, package, repeats):
    torch.manual_seed(812)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())
    with safe_open(checkpoint / index["weight_map"][tensor], framework="pt", device="cuda:0") as file:
        weight = file.get_tensor(tensor)
    n, k = weight.shape
    target = torch.nn.Linear(k, n, bias=False, device="meta", dtype=weight.dtype)
    target.weight = torch.nn.Parameter(weight, requires_grad=False)
    draft = load(target, package)
    x = torch.randn((1, 1, k), device=weight.device, dtype=weight.dtype)
    graphs = {}
    same = 0
    max_error = 0.
    for _ in range(32):
        x.normal_()
        ordinary, proposal = target(x), draft(x)
        same += int(ordinary.argmax() == proposal.argmax())
        max_error = max(max_error, (ordinary.float() - proposal.float()).abs().max().item())
    for name, head in (("bf16", target), ("int8", draft)):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            head(x).argmax(-1)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            token = head(x).argmax(-1)
        graphs[name] = (graph, token)
    samples = {name: [] for name in graphs}
    for i in range(7):
        order = list(graphs) if i % 2 == 0 else list(reversed(graphs))
        for name in order:
            graph, _ = graphs[name]
            graph.replay()
            torch.cuda.synchronize()
            begin = perf_counter()
            for _ in range(repeats):
                graph.replay()
            torch.cuda.synchronize()
            samples[name].append((perf_counter() - begin) * 1000 / repeats)
    timings = {n: median(row) for n, row in samples.items()}
    return {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "seed": 812,
            "target_shape": [n, k], "draft_shape": list(draft.weight.shape),
            "extra_device_bytes": sum(t.numel() * t.element_size() for t in
                                      (draft.weight, draft.scales, draft.scratch, draft.x_scales)),
            "same_proposal_for_random_hidden": same, "sampled_hidden_states": 32,
            "max_abs_logit_delta": max_error, "replays_per_sample": repeats,
            "graph_median_ms": timings, "graph_trials_ms": samples,
            "vocabulary_stage_speedup": timings["bf16"] / timings["int8"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("tensor")
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=60)
    a = p.parse_args()
    a.output.write_text(json.dumps(benchmark(a.checkpoint, a.tensor, a.package, a.repeats), indent=2) + "\n")
