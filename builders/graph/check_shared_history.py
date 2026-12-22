"""Audit shared matrix producers across causal layers and parallel attention branches."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from torch import nn

from .batch import sha
from .check_generation import plain, run
from .check_resume import check_resume
from .check_sdpa import reference
from .frontends import onnx_graph, torch_graph
from .ir import apply_plan
from .graph_sessions import exercise


class SharedHistory(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(64, 64)
        self.key = nn.Linear(64, 32, bias=False)
        self.value = nn.Linear(64, 32, bias=False)
        self.query = nn.Linear(64, 64, bias=False)
        self.output = nn.Linear(64, 64, bias=False)

    def forward(self, ids):
        x = self.embedding(ids)
        k = self.key(x).view(len(ids), 2, 16).transpose(0, 1)
        v = self.value(x).view(len(ids), 2, 16).transpose(0, 1)

        def read(data):
            q = data.view(len(ids), 4, 16).transpose(0, 1)
            y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            return y.transpose(0, 1).reshape_as(data)

        hidden = x + read(x)
        return self.output(hidden + read(self.query(hidden)))


class ForkJoin(SharedHistory):
    """Two branches share keys only. A third reader reuses the first value."""
    def __init__(self):
        super().__init__()
        self.other = nn.Linear(64, 32, bias=False)

    def forward(self, ids):
        x = self.embedding(ids)
        keys = self.key(x).view(len(ids), 2, 16).transpose(0, 1)
        first = self.value(x).view(len(ids), 2, 16).transpose(0, 1)
        second = self.other(x).view(len(ids), 2, 16).transpose(0, 1)

        def read(data, values):
            q = data.view(len(ids), 4, 16).transpose(0, 1)
            y = nn.functional.scaled_dot_product_attention(q, keys, values, is_causal=True, enable_gqa=True)
            return y.transpose(0, 1).reshape_as(data)

        merged = read(x, first) + read(self.query(x), second)
        return self.output(x + read(merged, first))


def audit(host, base, dest, model, cases, expected):
    """Keep free-running differences separate from incremental vs full checks."""
    controls, differences, peak = [], [], 0.0
    for (prompt, count), (gold, _) in zip(cases, expected, strict=True):
        request = dict(token_ids=prompt, max_new_tokens=count)
        generated = plain(host, dest, request)["ok"]["token_ids"]
        assert len(generated) == count
        consumed = prompt + generated[:-1]
        padded = consumed + [0]*(64-len(consumed))
        fresh = plain(host, base, dict(token_ids=padded))["ok"]["values"]
        full = torch.tensor(fresh).reshape(64, 64)[:len(consumed)]
        assert full[len(prompt)-1:].argmax(-1).tolist() == generated
        teacher = torch.stack([model(torch.tensor(consumed[:n]))[-1].float()
                               for n in range(1, len(consumed)+1)])
        torch.testing.assert_close(full, teacher, atol=0.0078125, rtol=0.01)
        peak = max(peak, float((full-teacher).abs().max()))
        for i, token in enumerate(generated):
            pos = len(prompt)-1+i
            other = int(teacher[pos].argmax())
            if token != other:
                candidates = [token, other]
                differences.append(dict(prompt_length=len(prompt), generated_index=i,
                                        common_free_prefix=generated[:i] == gold[:i],
                                        native=token, torch=other, native_scores=full[pos, candidates].tolist(),
                                        torch_scores=teacher[pos, candidates].tolist()))
        controls.append((generated, full))
    return controls, differences, peak


@torch.no_grad()
def check(host, worker, tools, root, topology):
    torch.manual_seed(13)
    model = topology().eval().bfloat16()
    ids = torch.arange(64)
    pt, on = root/"decoder.pt2", root/"decoder.onnx"
    torch.export.save(torch.export.export(model, (ids,)), pt)
    subprocess.run([sys.executable, "-B", tools/"standard_onnx.py", pt, on, "--external-data"], check=True)
    cases = [([3, 6, 9], 33), (list(range(33)), 8)]
    expected = [reference(model, *case) for case in cases]
    previous = None
    reports = {}
    for name, source in (("torch", torch_graph(pt)), ("onnx", onnx_graph(on))):
        base, ir, path = root/(name+"-base"), root/(name+"-ir"), root/(name+".json")
        dest, multi = root/name, root/(name+"-multi")
        source.package(base, worker)
        full = plain(host, base, dict(token_ids=ids.tolist()))["ok"]
        torch.testing.assert_close(torch.tensor(full["values"]).reshape(64, 64), model(ids).float(),
                                   atol=0.0078125, rtol=0.01)
        source.export_ir(ir, inspect_worker=worker)
        subprocess.run([sys.executable, "-I", tools/"prefix.py", ir, path, "--greedy", "--prefill-rows", "64"],
                       check=True, stdout=subprocess.DEVNULL)
        plan = json.loads(path.read_bytes())
        reads = [n["args"][1:] for n in source.nodes if n["op"] == "causal_sdpa"]
        producers = {item for pair in reads for item in pair}
        count = 3 if topology is ForkJoin else 2
        assert len(reads) == count and len(producers) == count and reads[0] == reads[-1]
        assert len({k for k, _ in reads}) == 1
        assert plan["fallback"] is None and sorted(producers) == sorted(plan["history"])
        apply_plan(ir, dest, worker, plan=plan)
        controls, differences, teacher_peak = audit(host, base, dest, model, cases, expected)
        samples, peak, turns = run(host, dest, cases, controls, "append")
        assert peak == 0, "incremental and full native scores differ"
        check_resume(host, dest, cases[0][0], controls[0][0], samples[0], capacity=len(ids))
        apply_plan(ir, multi, worker, plan=plan, batch_size=2, max_sessions=3)
        sessions = exercise(host, multi)
        identity = (full, plan, samples, sha(dest/"package/muxrt_model.json"),
                    sessions["manifest_sha256"], sessions["isolated_ids"])
        if previous is not None:
            assert previous == identity
        previous = identity
        reports[name] = dict(nodes=len(source.nodes), readers=reads, history=plan["history"],
                             graph_sha256=plan["graph_sha256"], weights_sha256=plan["weights_sha256"],
                             plan_sha256=sha(path), turns=turns, native_incremental_error=peak,
                             same_history_differences=differences, torch_logit_error=teacher_peak,
                             torch_tokens_match=all(c[0] == e[0] for c, e in zip(controls, expected, strict=True)),
                             native_generated=[tokens for tokens, _ in controls],
                             torch_generated=[tokens for tokens, _ in expected], sessions=sessions)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "worker", "tools"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = dict(host=sha(args.host), worker=sha(args.worker), torch=torch.__version__)
    for model in (SharedHistory, ForkJoin):
        with tempfile.TemporaryDirectory() as folder:
            result[model.__name__] = check(args.host.resolve(), args.worker.resolve(), args.tools.resolve(),
                                           Path(folder), model)
    print(json.dumps(result))
    if not all(row["torch_tokens_match"] and not row["same_history_differences"]
               for name in ("SharedHistory", "ForkJoin") for row in result[name].values()):
        sys.exit("PyTorch token parity failed. See same_history_differences in the report.")
