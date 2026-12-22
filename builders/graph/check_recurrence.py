"""Verify bounded filters, attention and matrix state in one decoder session."""
import argparse
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from axonmill.compilers.prefix import compile_plan, verify_import
from .check_generation import run
from .check_resume import check_resume
from .ir import Graph


def interleave(host, folder, cases, expected):
    from .graph_group import serving, call

    with serving(host, folder/"deploy.json") as (sock, _):
        def begin(name, i):
            request = dict(token_ids=cases[i][0], max_new_tokens=14, more_generation=True)
            reply = call(sock, dict(id=name, model="graph", task="forward", input=request), timeout=15)
            assert reply.get("partial", {}).get("token_ids") == expected[i][0][:14], str(reply)[:300]

        def end(name):
            chunk = dict(sequence=0, end=True, data=dict(max_new_tokens=19))
            return call(sock, dict(append_input=name, chunk=chunk), timeout=15)

        begin("left", 0)
        begin("right", 2)
        assert call(sock, dict(cancel="left"))["cancel_requested"]
        assert "error" in end("left")
        begin("replacement", 0)
        for name, i in (("right", 2), ("replacement", 0)):
            reply = end(name)
            assert reply.get("ok") == {"token_ids": expected[i][0]}, str(reply)[:300]


def check(host, worker, root, width):
    graph = Graph()
    vocab, capacity, heads = 16, 97, 2
    generator = torch.Generator().manual_seed(79)
    table = torch.eye(vocab, dtype=torch.bfloat16)

    def weight(name, t):
        return graph.weight(name, list(t.shape), t.contiguous().view(torch.uint16).numpy().tobytes())

    def project(name, source, w):
        return graph.emit(name, "linear", [source, weight(name+"_w", w)])

    x = graph.embedding("ids", weight("table", table), capacity)
    taps = torch.tensor([.125, -.25, .5, 1.]).bfloat16()[:, None].expand(-1, vocab)
    copied = project("copy", x, table)
    v = graph.emit("filter", "causal_filter", [copied, weight("taps", taps)])
    # Two value heads share a query/key head, with different update gates.
    qk = torch.randint(-2, 3, (width, vocab), generator=generator).bfloat16()/16
    q = project("query", x, qk)
    k = project("key", x, -qk)
    controls = torch.tensor([[.875, .5], [.75, .25]]).bfloat16()
    decay, gain = [project(name, x, gate[:, None].expand(-1, vocab))
                   for name, gate in zip(("decay", "gain"), controls)]
    r = graph.emit("recurrence", "gated_delta", [q, k, v, decay, gain], width=width)
    zeros = project("zero", x, table*0)
    context = graph.emit("context", "causal_gqa", [zeros, x, x], width=vocab)
    graph.emit("logits", "add", [context, r])

    def reference(prompt, count):
        tokens = prompt.copy()
        state = torch.zeros(heads, width, vocab//heads)
        samples = []
        for pos in range(len(prompt)+count-1):
            values = table[tokens[:pos+1]]
            query = qk[:, tokens[pos]].float()
            key = -query
            value = (F.pad(values.float(), (0, 0, 3, 0))[-4:]*taps.float()).sum(0).view(heads, -1)
            state *= controls[0, :, None, None].float()
            error = value - torch.einsum("k,hkv->hv", key, state)
            state += torch.einsum("k,hv->hkv", key, error*controls[1, :, None])
            y = torch.einsum("k,hkv->hv", query, state).flatten().bfloat16()
            scores = torch.full((len(values),), 1/len(values)).bfloat16()
            logits = y + scores @ values
            samples.append(logits.float())
            if pos+1 >= len(prompt):
                tokens.append(int(logits.argmax()))
        return tokens[len(prompt):], torch.stack(samples)

    cases = [([4, 1, 7], 33), ([1], 16), ([7, 4, 1], 33),
             (torch.randint(vocab, (82,), generator=generator).tolist(), 16)]
    expected = [reference(*case) for case in cases]
    base = root/"base"
    graph.package(base, worker)
    gold = None
    for mode in ("replay", "append"):
        dest = root/mode
        plan = compile_plan(base, force_replay=mode == "replay", greedy=True,
                            ring_history=True, prefill_rows=16)
        graph.package(dest, worker, plan=plan)
        verify_import(dest, plan, 1)
        for limit in ([None] if mode == "replay" else [1, 7, 16]):
            samples, peak, _ = run(host, dest, cases, expected, mode, limit)
            if gold is not None:
                assert samples == gold
            gold = samples
            print(width, mode, limit, peak, flush=True)
        if mode == "append":
            check_resume(host, dest, cases[0][0], expected[0][0], gold[0], capacity=capacity)
            pair = root/"pair"
            graph.package(pair, worker, plan=plan, max_sessions=2)
            verify_import(pair, plan, 1, max_sessions=2)
            interleave(host, pair, cases, expected)
            print(width, "resume and interleaved cancellation passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for width in (7, 128):
        with tempfile.TemporaryDirectory() as tmp:
            check(args.host.resolve(), args.worker.resolve(), Path(tmp), width)
