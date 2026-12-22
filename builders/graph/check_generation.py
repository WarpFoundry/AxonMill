"""Run teacher-free token generation against full Torch prefixes and native replay."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from .frontends import onnx_graph, torch_graph
from .ir import apply_plan
from .check_resume import check_resume


class Decoder(torch.nn.Module):
    def __init__(self, capacity, vocab, width):
        super().__init__()
        self.table = torch.nn.Embedding(vocab, width)
        self.query = torch.nn.Parameter(torch.eye(width)/width)
        self.head = torch.nn.Parameter(torch.randn(width, vocab)/width)
        self.register_buffer("mask", torch.full((capacity, capacity), -torch.inf).triu(1))

    def forward(self, ids):
        x = self.table(ids)
        scores = (x @ self.query) @ x.t()
        return (torch.softmax(scores + self.mask, dim=-1) @ x + x) @ self.head


def train(capacity, vocab):
    # A deterministic next-token task. The attention history affects the logits.
    model = Decoder(capacity, vocab, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.035)
    for i in range(80):
        seq = (torch.arange(capacity+1)*7+i) % vocab
        loss = torch.nn.functional.cross_entropy(model(seq[:-1]), seq[1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval().bfloat16()


def reference(model, prompt, count):
    tokens, rows = list(prompt), []
    for pos in range(len(prompt)+count-1):
        ids = torch.tensor(tokens[:pos+1])
        result = torch.func.functional_call(model, {"mask": model.mask[:pos+1, :pos+1]}, (ids,))
        rows.append(result[-1].float())
        if pos+1 >= len(prompt):
            tokens.append(int(rows[-1].argmax()))
    return tokens[len(prompt):], torch.stack(rows)


def plain(host, folder, request):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"))
    env.pop("MUXRT_MEASURE_WORKER_STEPS", None)
    env.pop("PYTHONPATH", None)
    line = json.dumps(dict(id="plain", model="graph", task="forward", input=request))
    raw = subprocess.check_output([host, "run", folder/"deploy.json"], input=line+"\n",
                                  text=True, env=env, timeout=30)
    return json.loads(raw)


def run(host, folder, cases, expected, phase, limit=None):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"), MUXRT_POLICY="round-robin",
               MUXRT_MEASURE_WORKER_STEPS="1")
    env.pop("PYTHONPATH", None)
    deploy = folder/"deploy.json"
    commands = [[host, "run", deploy], [host, "stream", deploy, "--reuse"]]
    lines = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", trace=True,
                                    input=dict(token_ids=p, max_new_tokens=n, trace_logits=True,
                                               **({"prefill_rows": limit} if limit else {}))))+"\n"
                    for i, (p, n) in enumerate(cases))
    peak = 0.
    gold, turns = [], []
    for cmd in commands:
        result = subprocess.run(cmd, input=lines, stdout=subprocess.PIPE, env=env,
                                text=True, check=True, timeout=60)
        rows = list(map(json.loads, result.stdout.splitlines()))
        if cmd[1] == "run":
            rows.sort(key=lambda r: int(r["id"]))
        for i, (row, (ids, logits)) in enumerate(zip(rows, expected, strict=True)):
            assert row.get("ok") == {"token_ids": ids}, (str(row)[:600], ids)
            trace = row["trace"]
            if phase == "append":
                prompt = len(cases[i][0])
                widths, start = [], 0
                while start < prompt:
                    available = 16-start%16 if start%16 else prompt-start
                    widths.append(min(limit or prompt, available, prompt-start))
                    start += widths[-1]
                assert [s["phase"] for s in trace] == ["prefill"]*len(widths)+["decode"]*(len(ids)-1)
                assert [s["resources"]["operators"][0]["rows"] for s in trace] == widths+[1]*(len(ids)-1)
            else:
                assert [s["phase"] for s in trace] == [phase]*len(logits)
            samples = [op for s in trace for op in s["resources"]["operators"] if "logits" in op]
            assert [s["position"] for s in samples] == list(range(len(logits)))
            actual = torch.tensor([s["logits"] for s in samples])
            torch.testing.assert_close(actual, logits, atol=0.0078125, rtol=0.01)
            peak = max(peak, float((actual-logits).abs().max()))
            if cmd[1] == "run":
                gold.append(samples)
                turns.append(len(trace))
            else:
                assert gold[i] == samples
    return gold, peak, turns


def terminal_suffix_check(args, root, mode="chain"):
    root = root/mode
    root.mkdir()
    from .ir import Graph
    graph = Graph()
    table = torch.eye(16, dtype=torch.bfloat16)
    weight = graph.weight("tied", [16, 16], table.view(torch.uint16).numpy().tobytes())
    scale = graph.weight("scale", [16], torch.ones(16, dtype=torch.bfloat16).view(torch.uint16).numpy().tobytes())
    x = graph.embedding("ids", weight, 64)
    if mode == "chain":
        y = graph.emit("residual", "add", [x, x])
    else:
        # The two projections share an input but neither consumes the other.
        left = graph.weight("gate", [16, 16], table.view(torch.uint16).numpy().tobytes())
        right = graph.weight("up", [16, 16], table.view(torch.uint16).numpy().tobytes())
        a = graph.emit("gate_projection", "linear", [x, left])
        b = graph.emit("up_projection", "linear", [x, right])
        gate = graph.emit("activation", "silu", [a])
        y = graph.emit("product", "mul", [b, gate])
    y = graph.emit("skip", "add", [y, x])
    y = graph.emit("norm", "rms", [y, scale], eps=1e-5)
    graph.emit("scores", "linear", [y, weight])
    base, path = root/"suffix-base", root/"suffix.json"
    graph.package(base, args.worker)
    options = [] if mode=="chain" else ["--terminal-projections", mode]
    subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy", *options], check=True)
    plan = json.loads(path.read_bytes())
    terminal = len(graph.nodes)-1
    expected = [f"n{i}" for i in range(1, terminal)]
    assert plan["last_rows"] == expected
    active = set(range(1, terminal+1))
    if mode == "--pair-projections":
        assert plan["paired_gates"] == ["n4"]
        active -= {1, 2, 3}
    for bad in ([], expected[:-1], ["n0", *expected], expected[::-1]):
        try:
            graph.package(root/"bad-suffix", args.worker, plan=dict(plan, last_rows=bad))
        except ValueError as exc:
            assert "invalid terminal suffix" in str(exc), exc
        else:
            raise AssertionError("invalid terminal suffix accepted")
    for width in (1, 4):
        dest = root/f"suffix-{width}"
        graph.package(dest, args.worker, plan=plan, batch_size=width)
        prompts = [[i % 16 for i in range(n)] for n in (3, 8, 17, 35)]
        for flag in ("bindings", "1"):
            wire = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", trace=True,
                           input=dict(token_ids=ids, max_new_tokens=2, trace_logits=flag=="1")))+"\n"
                           for i, ids in enumerate(prompts))
            env = dict(os.environ, MUXRT_CACHE=str(dest/"cache"), MUXRT_POLICY="round-robin",
                       MUXRT_MEASURE_WORKER_STEPS=flag)
            data = subprocess.check_output([args.host, "run", dest/"deploy.json"], env=env,
                                           input=wire, text=True, timeout=60)
            answers = sorted(map(json.loads, data.splitlines()), key=lambda r: int(r["id"]))
            for answer, ids in zip(answers, prompts, strict=True):
                assert answer["ok"]["token_ids"] == [ids[-1]]*2
                for step in answer["trace"]:
                    ops = step["resources"]["operators"]
                    counts = {op["node"]: op["rows"] for op in ops if "rows" in op and "node" in op}
                    assert set(counts) == active | {0}
                    assert {counts[i] for i in active} == {1 if flag=="bindings" else counts[0]}
                if flag=="1":
                    scores = [op["logits"] for step in answer["trace"]
                              for op in step["resources"]["operators"] if "logits" in op]
                    assert torch.tensor(scores).argmax(1).tolist() == ids+[ids[-1]]
    print("Terminal suffix matches across page boundaries, mixed requests and complete diagnostics")


def terminal_check(args, root):
    from .ir import Graph
    graph = Graph()
    table = torch.eye(16, dtype=torch.bfloat16)
    weight = graph.weight("tied", [16, 16], table.view(torch.uint16).numpy().tobytes())
    x = graph.embedding("ids", weight, 528)
    graph.emit("scores", "linear", [x, weight])
    base = root/"terminal-base"
    path = root/"terminal.json"
    graph.package(base, args.worker)
    subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy",
                    "--prefill-rows", "512"], check=True)
    plan = json.loads(path.read_text())
    assert plan["last_logits"] == "n1" and plan["prefill_rows"] == 512
    path = root/"skip.json"
    subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy",
                    "--prefill-rows", "512", "--skip-prompt-logits"], check=True)
    skip = json.loads(path.read_text())
    assert skip == dict(plan, skip_prompt_logits=True)
    for bad in (False, 1, "true", None):
        try:
            graph.package(root/"bad-skip", args.worker, plan=dict(plan, skip_prompt_logits=bad))
        except ValueError as exc:
            assert "invalid skip_prompt_logits" in str(exc), exc
        else:
            raise AssertionError("invalid skip flag accepted")
    # A non-page-aligned diagnostic limit must retain every logit position
    # and leave both ordinary generation and binding traces unchanged.
    capped = root/"diagnostic"
    graph.package(capped, args.worker, plan=dict(skip, diagnostic_rows=17, scratch_slots=[0, 1]))
    inspection = json.loads((capped/"mapping.json").read_bytes())
    assert inspection["scratch_bounds"] == {"n0": 16384, "n1": 768}
    for slots, reason in (([0, 0], "overlapping scratch lifetimes"),
                          ([0], "scratch assignment count mismatch"),
                          ([1, 0], "invalid scratch slot"),
                          ([False, 1], "invalid prefix scratch slots")):
        try:
            graph.package(root/"bad-slots", args.worker, plan=dict(plan, scratch_slots=slots))
        except ValueError as exc:
            assert reason in str(exc), exc
        else:
            raise AssertionError("invalid prefix scratch layout accepted")
    for bad in (0, -1, 513, 1.5, True):
        try:
            graph.package(root/"bad-budget", args.worker, plan=dict(plan, diagnostic_rows=bad))
        except ValueError as exc:
            assert "invalid diagnostic_rows" in str(exc)
        else:
            raise AssertionError("invalid diagnostic row count accepted")
    for flag in ("1", "bindings"):
        env = dict(os.environ, MUXRT_MEASURE_WORKER_STEPS=flag, MUXRT_CACHE=str(capped/"cache"))
        ids = [i%16 for i in range(35)]
        request = dict(id="diag", model="graph", task="forward", trace=True,
                       input=dict(token_ids=ids, max_new_tokens=2, prefill_rows=512 if flag=="1" else 17,
                                  trace_logits=flag=="1"))
        answer = json.loads(subprocess.check_output([args.host, "run", capped/"deploy.json"],
                            env=env, input=json.dumps(request)+"\n", text=True, timeout=30))
        assert answer["ok"]["token_ids"] == [2, 2], str(answer)[:300]
        operators = [op for step in answer["trace"] for op in step["resources"]["operators"]]
        rows = [op["rows"] for op in operators if "projection_kernel" in op]
        skipped = [op["node"] for op in operators if op.get("skipped_prompt_logits")]
        assert skipped == ([] if flag == "1" else [1, 1]), skipped
        assert rows == ([17, 15, 3, 1] if flag == "1" else [1, 1]), rows
        if flag == "1":
            scores = [op for op in operators if "logits" in op]
            assert [op["position"] for op in scores] == list(range(36))
            assert [op["logits"] for op in scores] == table[ids+[2]].float().tolist()
    # A paused prompt has no prediction even at its current end.
    env = dict(os.environ, MUXRT_CACHE=str(capped/"cache"), MUXRT_MEASURE_WORKER_STEPS="bindings")
    deploy = capped/"deploy.json"
    sdk = [args.host, "stream", deploy, "--reuse"]
    job = dict(id="pause", model="graph", task="forward", trace=True,
               input=dict(token_ids=[3]*11, max_new_tokens=2, more_prompt=True))
    chunk = dict(sequence=0, end=True, data=dict(token_ids=[5]*6))
    wire = "".join(json.dumps(row)+"\n" for row in (job, chunk))
    out = subprocess.check_output(sdk, input=wire, env=env, text=True, timeout=30)
    partial, final = map(json.loads, out.splitlines())
    assert partial["partial"] == {"accepted_tokens": 11}
    assert final["ok"]["token_ids"] == [5, 5]
    assert sum(op.get("skipped_prompt_logits", False) for step in final["trace"]
               for op in step["resources"]["operators"]) == 2

    # A single batch may contain final and nonfinal prompt blocks.
    batch = root/"skip-batch"
    graph.package(batch, args.worker, plan=skip, batch_size=4)
    jobs = [dict(id=str(i), model="graph", task="forward", trace=True,
                 input=dict(token_ids=[i]*n, max_new_tokens=2, prefill_rows=16))
            for i, n in enumerate((16, 17, 32, 33), 1)]
    wire = "".join(json.dumps(row)+"\n" for row in jobs)
    out = subprocess.check_output([args.host, "run", batch/"deploy.json"], input=wire,
                                  env=dict(env, MUXRT_CACHE=str(batch/"cache")), text=True, timeout=30)
    replies = {row["id"]: row for row in map(json.loads, out.splitlines())}
    for i, count in enumerate((0, 1, 1, 2), 1):
        reply = replies[str(i)]
        assert reply["ok"]["token_ids"] == [i, i]
        ops = [op for step in reply["trace"] for op in step["resources"]["operators"]]
        assert sum(op.get("skipped_prompt_logits", False) for op in ops) == count
        assert sum("projection_kernel" in op for op in ops) == 2
    print("Intermediate prompt projection omission checked across pauses, mixed blocks and full traces")
    prompt = [1]*511+[9]
    for mode in ("tail", "all"):
        dest = root/mode
        if mode == "all":
            del plan["last_logits"]
        graph.package(dest, args.worker, plan=plan)
        for limit in (127, 512):
            result = plain(args.host, dest, dict(token_ids=prompt, max_new_tokens=17, prefill_rows=limit))
            assert result["ok"]["token_ids"] == [9]*17
        # Kernel observation preserves the production terminal extent.
        # Full logit diagnostics deliberately expand it to all prompt rows.
        request = dict(id="bindings", model="graph", task="forward", trace=True,
                       input=dict(token_ids=[1, 2, 9], max_new_tokens=2))
        for flag in ("bindings", "1"):
            env = dict(os.environ, MUXRT_MEASURE_WORKER_STEPS=flag, MUXRT_CACHE=str(dest/"cache"))
            answer = json.loads(subprocess.check_output([args.host, "run", dest/"deploy.json"],
                                env=env, input=json.dumps(request)+"\n", text=True, timeout=30))
            assert answer["ok"]["token_ids"] == [9, 9]
            projections = [op for step in answer["trace"] for op in step["resources"]["operators"]
                           if "projection_kernel" in op]
            assert [op["rows"] for op in projections] == [1 if flag == "bindings" and mode == "tail" else 3, 1]
            assert all(op["packed"] and op["tiles"] == 1 for op in projections)
    try:
        graph.package(root/"bad-tail", args.worker, plan=dict(plan, last_logits="n0"))
    except ValueError as exc:
        assert "invalid terminal projection" in str(exc)
    else:
        raise AssertionError("invalid terminal projection accepted")
    manifest = root/"tail/package/muxrt_model.json"
    package = json.loads(manifest.read_text())
    package["targets"]["cuda"]["worker_options"]["graph"]["prefix"]["last_logits"] = "n0"
    manifest.write_text(json.dumps(package))
    result = plain(args.host, root/"tail", dict(token_ids=[1], max_new_tokens=1))
    assert "invalid terminal projection" in str(result)
    print("Terminal projection, 32-page appends and invalid plans checked")


def transposed_head_check(args, root):
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            table = torch.randint(-1, 2, (48, 16), generator=torch.Generator().manual_seed(42)).float()/4
            self.table = torch.nn.Embedding.from_pretrained(table)
            self.register_buffer("mask", torch.full((35, 35), -torch.inf).triu(1))

        def forward(self, ids):
            weight = self.table.weight.transpose(-1, 0)
            x = self.table(ids)
            return torch.mm(torch.softmax(x @ x.t() + self.mask, -1) @ x, weight)

    model = Tied().eval().bfloat16()
    x = torch.arange(35)
    pt, on = root/"tied.pt2", root/"tied.onnx"
    torch.export.save(torch.export.export(model, (x,)), pt)
    torch.onnx.export(model, (x,), on, opset_version=17, dynamo=False, do_constant_folding=False)
    cases = [([1, 2, 5], 25), (list(range(18)), 13)]
    expected = [reference(model, p, n) for p, n in cases]
    previous = None
    for name, source in (("pt", torch_graph(pt)), ("on", onnx_graph(on))):
        base, dest = root/f"tied-{name}", root/f"tied-{name}-append"
        source.package(base, args.worker)
        full = plain(args.host, base, dict(token_ids=x.tolist()))["ok"]
        torch.testing.assert_close(torch.tensor(full["values"]).reshape(35, 48), model(x).float(),
                                   atol=0.0078125, rtol=0.01)
        prepared = root/f"tied-{name}-ir"
        source.export_ir(prepared, inspect_worker=args.worker)
        assert {f.name for f in prepared.iterdir()} == {"graph.json", "weights.bin", "target.json"}
        path = dest.with_suffix(".json")
        subprocess.run([sys.executable, "-I", args.optimizer, prepared, path, "--greedy", "--pair-projections"], check=True)
        plan = json.loads(path.read_text())
        assert plan["last_logits"] == "n6" and plan["key_views"] == {"n1": "n0"}
        assert source.nodes[-1]["args"] == ["n5", "w0"] and len(source.constants) == 2
        apply_plan(prepared, dest, args.worker, plan=plan)
        result = run(args.host, dest, cases, expected, "append")
        logical = json.loads((prepared/"graph.json").read_bytes())
        logical.pop("sources")  # Frontends attach different names to the same data.
        target = json.loads((prepared/"target.json").read_bytes())
        assert not {"workspace_bytes", "scratch_slots", "scratch_bounds"} & target["capabilities"].keys()
        record = (logical, target, full, plan, result)
        if previous is not None:
            assert previous == record
        previous = record


def shared_table_check(args, root):
    from .ir import Graph
    # Every row, 16-feature panel and lane must round-trip. A third reader
    # using ordinary matrix multiplication forces the canonical layout.
    table = torch.randint(-3, 4, (48, 48), generator=torch.Generator().manual_seed(11)).bfloat16()
    prompt = [(i*17+11) % 48 for i in range(48)]
    rows = table[prompt]
    for mixed in (False, True):
        graph = Graph()
        tied = graph.weight("table", [48, 48], table.view(torch.uint16).numpy().tobytes())
        x = graph.embedding("ids", tied, len(prompt))
        scores = graph.emit("head", "linear", [x, tied])
        expected = rows @ table.T
        if mixed:
            other = graph.emit("other", "matmul", [x, tied])
            graph.emit("sum", "add", [scores, other])
            expected += rows @ table
        dest = root/f"shared-{mixed}"
        graph.package(dest, args.worker)
        layouts = json.loads((dest/"mapping.json").read_text())["projection_layouts"]["weights"]
        assert layouts[tied]["paired_gate"] is not mixed
        assert layouts[tied].get("reason") == ("canonical_reader" if mixed else None)
        result = plain(args.host, dest, dict(token_ids=prompt))
        actual = torch.tensor(result["ok"]["values"]).reshape_as(expected)
        torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)
    # The final stripe contains only one panel. Gather both sides of the
    # stripe boundary from the same table used for the output projection.
    table = torch.randint(-1, 2, (2064, 2048), generator=torch.Generator().manual_seed(42)).bfloat16()
    prompt = [0, 7, 15, 16, 2047, 2048, 2063]
    graph = Graph()
    tied = graph.weight("table", list(table.shape), table.view(torch.uint16).numpy().tobytes())
    x = graph.embedding("ids", tied, len(prompt))
    graph.emit("head", "linear", [x, tied])
    dest = root/"shared-wide"
    graph.package(dest, args.worker)
    layouts = json.loads((dest/"mapping.json").read_text())["projection_layouts"]["weights"]
    assert layouts[tied]["staging_bytes"] == 8 << 20
    actual = plain(args.host, dest, dict(token_ids=prompt))["ok"]["values"]
    expected = (table[prompt].float() @ table.float().T).bfloat16()
    torch.testing.assert_close(torch.tensor(actual).reshape_as(expected), expected.float(), rtol=0, atol=0)
    print("Packed and mixed-use embedding tables match the canonical reference")


def gated_blocks(args, root):
    from .ir import Graph
    # Expose the product directly as logits. Include reversed operands,
    # one-row steps, incomplete tiles and each packed K loop.
    for width in (16, 17, 32, 64, 192):
        graph = Graph()
        rng = torch.Generator().manual_seed(width)
        def weight(name):
            value = torch.randint(-5, 6, (32, width), generator=rng).bfloat16()/16
            return graph.weight(name, list(value.shape), value.view(torch.uint16).numpy().tobytes()), value
        ids, table = weight("table")
        left, a = (ids, table) if width in (32, 192) else weight("gate")
        right, b = weight("up")
        x = graph.embedding("input", ids, 65)
        gate = graph.emit("left", "linear", [x, left])
        activated = graph.emit("activation", "silu", [gate])
        up = graph.emit("right", "linear", [x, right])
        graph.emit("product", "mul", [up, activated])
        base, path = root/f"base-{width}", root/f"pair-{width}.json"
        graph.package(base, args.worker)
        subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy",
                        "--pair-projections"], check=True)
        plan = json.loads(path.read_text())
        if width == 17:
            # An offline recommendation cannot override the actual loader.
            assert "paired_gates" not in plan
            mapping = json.loads((base/"mapping.json").read_text())
            for item in mapping["projection_layouts"]["weights"].values():
                assert item["reason"] == "channel_alignment"
                item.update(layout="packed", paired_gate=True)
                del item["reason"]
            (base/"mapping.json").write_text(json.dumps(mapping))
            forged = root/"forged.json"
            subprocess.run([sys.executable, "-I", args.optimizer, base, forged, "--greedy",
                            "--pair-projections"], check=True)
            plan = json.loads(forged.read_text())
            assert plan["paired_gates"] == ["n4"]
            try:
                apply_plan(base, root/"invalid-layout", args.worker, plan=plan)
            except ValueError as exc:
                assert "matching packed weights" in str(exc), exc
            else:
                raise AssertionError("accepted incompatible projection layout")
            assert not (root/"invalid-layout").exists()
            continue
        assert plan["paired_gates"] == ["n4"]
        prompt = [(i*11+3) % len(table) for i in range(65)]
        rows = table[prompt]
        logits = (torch.nn.functional.silu(rows @ a.T)*(rows @ b.T)).float()
        expected = [([int(logits[-1].argmax())], logits)]
        gold = None
        for mode in ("control", "paired"):
            candidate = dict(plan)
            if mode == "control":
                del candidate["paired_gates"]
            dest = root/f"gate-{width}-{mode}"
            graph.package(dest, args.worker, plan=candidate)
            for limit in ((65,) if mode == "control" else (1, 7, 32, 65)):
                samples, _, _ = run(args.host, dest, [(prompt, 1)], expected, "append", limit)
                if gold is None:
                    gold = samples
                assert gold == samples, (width, limit)
        # An extra reader invalidates the proof even with updated digests.
        if width == 32:
            graph.nodes[3]["args"][0] = "n1"
            # n1 is also read by the SiLU, so it cannot be elided.
            try:
                graph.package(root/"invalid-pair", args.worker, plan={**plan, **graph.identity()})
            except ValueError as exc:
                assert "paired projection must be private" in str(exc), exc
            else:
                raise AssertionError("accepted a shared gate branch")
    print("Gated projection matches unfused logits for all row blocks")


def rotary_blocks(args, root, width, shared=False, mismatch=False):
    from .ir import Graph
    root.mkdir()
    graph = Graph()
    rng = torch.Generator().manual_seed(38)
    def weight(name, rows, cols):
        t = torch.randn(rows, cols, generator=rng).bfloat16()
        return graph.weight(name, list(t.shape), t.view(torch.uint16).numpy().tobytes())
    x = graph.embedding("ids", weight("table", 2*width, 2*width), 35)
    group = 2*width if mismatch else width
    norm = graph.emit("norm", "rms", [x, weight("scale", 1, group)], width=group, eps=1e-5)
    out = graph.emit("rotate", "rotary", [norm, weight("cos", 35, width), weight("sin", 35, width)])
    if shared:
        graph.emit("extra", "add", [norm, out])
    base, path = root/"base", root/"plan.json"
    graph.package(base, args.worker)
    subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy",
                    "--prefill-rows", "17", "--fuse-rms-rotary"], check=True)
    plan = json.loads(path.read_text())
    invalid = shared or mismatch
    assert plan.pop("rms_rotary", None) == (None if invalid else {"n2": "n1"})
    try:
        graph.package(root/"bad", args.worker, plan=dict(plan, rms_rotary={"n2": "n1" if invalid else "n0"}))
    except ValueError as error:
        assert "RMS rotary" in str(error), error
    else:
        raise AssertionError("invalid fusion accepted")
    if invalid:
        return
    compare_fusion(args, root, graph, plan, dict(plan, rms_rotary={"n2": "n1"}))


def residual_blocks(args, root, parallel=False):
    from .ir import Graph
    root.mkdir()
    graph = Graph()
    rng = torch.Generator().manual_seed(48)

    def weight(name, rows):
        data = torch.randn(rows, 576, generator=rng).bfloat16()
        return graph.weight(name, list(data.shape), data.view(torch.uint16).numpy().tobytes())

    table = weight("table", 48)
    x = graph.embedding("ids", table, 35)
    if parallel:
        def branch(name):
            proj = graph.emit(name, "linear", [x, weight(name+"_weight", 576)])
            return graph.emit(name+"_norm", "rms", [proj, weight(name+"_scale", 1)], eps=1e-5)
        x, y = branch("left"), branch("right")
    else:
        y = graph.emit("positive", "relu", [x])
    residual = graph.emit("sum", "add", [x, y])
    norm = graph.emit("norm", "rms", [residual, weight("scale", 1)], eps=1e-5)
    joined = graph.emit("join", "add", [norm, residual])
    graph.emit("logits", "linear", [joined, table])
    base, path = root/"base", root/"plan.json"
    graph.package(base, args.worker)
    subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy",
                    "--prefill-rows", "17", "--all-logits", "--fuse-residual-rms"], check=True)
    plan = json.loads(path.read_text())
    if parallel:
        from .ir import inspect_plan
        path = root/"parallel.json"
        subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy", "--prefill-rows",
                        "17", "--all-logits", "--fuse-residual-rms", "--parallel-linear"], check=True)
        fused = json.loads(path.read_text())
        assert fused == dict(plan, parallel_linear={"n1": "n3"})
        for pairs, batch in (({"n1": "n1"}, 1), ({"n3": "n1"}, 1), ({"n1": "n2"}, 1),
                             ({"n1": "n8"}, 1), ({"n3": "n1"}, 2)):
            try:
                inspect_plan(base, args.worker, plan=dict(plan, parallel_linear=pairs), batch_size=batch)
            except ValueError as error:
                assert "parallel" in str(error), error
            else:
                raise AssertionError("invalid parallel fusion accepted")
        compare_fusion(args, root, graph, plan, fused)
        return
    assert plan.pop("residual_rms") == {"n3": "n2"}
    for i, (source, batch) in enumerate((("n1", 1), ("n1", 2))):
        try:
            graph.package(root/f"bad-{i}", args.worker, plan=dict(plan, residual_rms={"n3": source}),
                          batch_size=batch)
        except ValueError as error:
            assert "residual RMS" in str(error), error
        else:
            raise AssertionError("invalid residual RMS fusion accepted")
    compare_fusion(args, root, graph, plan, dict(plan, residual_rms={"n3": "n2"}))


def compare_fusion(args, root, graph, plan, fused):
    req = dict(id="test", model="graph", task="forward", trace=True,
               input=dict(token_ids=list(range(31)), max_new_tokens=5, trace_logits=True))
    def sample(folder, proposal):
        graph.package(folder, args.worker, plan=proposal)
        result = json.loads(subprocess.check_output([args.host, "run", folder/"deploy.json"],
                            env=dict(os.environ, MUXRT_CACHE=str(root/"cache"), MUXRT_MEASURE_WORKER_STEPS="1"),
                            input=json.dumps(req)+"\n", text=True, timeout=60))
        rows = [op for step in result["trace"] for op in step["resources"]["operators"] if "logits" in op]
        assert [op["position"] for op in rows] == list(range(35))
        return result["ok"], [op["logits"] for op in rows]
    assert sample(root/"plain", plan) == sample(root/"fused", fused)

    if "residual_rms" not in fused:
        return

    # Different prompt lengths make the second plane start at different
    # offsets. Compare every score and require real cross-request dispatch.
    def mixed(folder, proposal):
        graph.package(folder, args.worker, plan=proposal, batch_size=2)
        wire = "".join(json.dumps(dict(req, id=str(n), input=dict(req["input"],
                       token_ids=list(range(n)))))+"\n" for n in (4, 7))
        raw = subprocess.check_output([args.host, "run", folder/"deploy.json"],
              env=dict(os.environ, MUXRT_CACHE=str(root/"cache"), MUXRT_POLICY="round-robin",
                       MUXRT_MEASURE_WORKER_STEPS="1"), input=wire, text=True, timeout=60)
        result = {}
        shared = set()
        for row in map(json.loads, raw.splitlines()):
            scores = []
            for step in row["trace"]:
                for op in step["resources"]["operators"]:
                    if "logits" in op:
                        assert op["position"] == len(scores)
                        scores.append(op["logits"])
                    if op.get("projection_requests") == 2 and "parallel_columns" in op:
                        shared.add(step["phase"])
            assert len(scores) == int(row["id"])+4
            result[row["id"]] = row["ok"], scores
        assert set(result) == {"4", "7"}
        if "parallel_linear" in proposal:
            assert shared == {"prefill", "decode"}, shared
        return result

    assert mixed(root/"batch-control", plan) == mixed(root/"batch-dual", fused)


def attention_batch_check(args, root, graph, plan, serial, vocab):
    # Different histories and offsets in the same launch, including a row
    # with both a complete eight-query tile and an incomplete final tile.
    dest = root/"gqa-batch"
    graph.package(dest, args.worker, plan=plan, batch_size=4)
    for lengths in ((3, 8, 15, 17), (127, 128, 193, 257), (511, 512, 513, 1022)):
        requests = [dict(id=str(i), model="graph", task="forward", trace=True,
                         input=dict(token_ids=[(j*37+11+i*13) % vocab for j in range(n)],
                                    max_new_tokens=4, trace_logits=True))
                    for i, n in enumerate(lengths)]
        wire = "".join(json.dumps(request)+"\n" for request in requests)
        expected = None
        for folder in (serial, dest):
            env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"), MUXRT_POLICY="round-robin",
                       MUXRT_MEASURE_WORKER_STEPS="1")
            raw = subprocess.check_output([args.host, "run", folder/"deploy.json"],
                                          input=wire, text=True, timeout=60, env=env)
            replies = sorted(map(json.loads, raw.splitlines()), key=lambda r: int(r["id"]))
            result, shared = [], set()
            for row, n in zip(replies, lengths, strict=True):
                samples = []
                for step in row["trace"]:
                    for op in step["resources"]["operators"]:
                        if "logits" in op:
                            assert op["position"] == len(samples)
                            samples.append(op["logits"])
                        if op.get("attention_tile_requests", 0) > 1:
                            shared.add("tile")
                        if op.get("attention_tail_requests", 0) > 1:
                            shared.add(step["phase"])
                assert len(samples) == n+3 and len(row["ok"]["token_ids"]) == 4
                result.append((row["ok"], samples))
            if expected is None:
                expected = result
            else:
                assert result == expected, lengths
                assert {"tile", "decode"} <= shared, shared
                if lengths[0] == 3:
                    assert "prefill" in shared
    print(f"Mixed paged GQA matches all serial logits for head width {vocab//2}")


def attention_blocks(args, root, width, *, sdpa=False):
    from .ir import Graph
    # Two query heads share one KV head. Expose attention directly as logits
    # so every output channel is checked, including the partial final page.
    graph = Graph()
    capacity = 1025
    table = torch.randint(-4, 5, (2*width, 2*width), generator=torch.Generator().manual_seed(19)).bfloat16()/8
    def weight(name, t):
        return graph.weight(name, list(t.shape), t.contiguous().view(torch.uint16).numpy().tobytes())
    x = graph.embedding("ids", weight("table", table), capacity)
    refs = []
    for i, part in enumerate(torch.eye(2*width, dtype=torch.bfloat16).chunk(2)):
        refs.append(graph.emit(f"proj{i}", "linear", [x, weight(f"w{i}", part)]))
    context = graph.emit("context", "causal_sdpa" if sdpa else "causal_gqa", [x, *refs], width=width)
    base, dest, path = root/"gqa-base", root/"gqa-append", root/"gqa.json"
    graph.package(base, args.worker)
    subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy",
                    "--prefill-rows", "512"], check=True)
    graph.package(dest, args.worker, plan=json.loads(path.read_text()))
    if sdpa:
        # Compare every paged output with independent single-request launches.
        attention_batch_check(args, root, graph, json.loads(path.read_bytes()), dest, len(table))
        return
    prompt = [(i*37+11) % len(table) for i in range(capacity)]
    q = table[prompt]
    k, v = q.chunk(2, dim=1)
    scores = q.view(capacity, 2, width).transpose(0, 1) @ k.T * (width**-0.5)
    scores += torch.full_like(scores, -torch.inf).triu(1)
    logits = (scores.float().softmax(-1).bfloat16() @ v).transpose(0, 1).reshape_as(q).float()
    cases, expected = [], []
    for length in (8, 16, 24, 127, 128, 129, 155, 513, 1025):
        cases.append((prompt[:length], 1))
        expected.append(([int(logits[length-1].argmax())], logits[:length]))
    gold = None
    for limit in (1, 8, 23, 128, 512):
        samples, _, _ = run(args.host, dest, cases, expected, "append", limit)
        if gold is None:
            gold = samples
        assert samples == gold, limit
    attention_batch_check(args, root, graph, json.loads(path.read_bytes()), dest, len(table))
    print("Paged attention matches serial logits across query groups, tails and offsets")
    if width == 64:
        y = graph.emit("residual", "add", [x, context])
        graph.emit("scores", "linear", [y, weight("head", table)])
        prompt_tail_check(args, root, graph)


def prompt_tail_check(args, root, graph):
    """A final query may be skipped, but its K/V inputs must still advance."""
    base, path = root/"prompt-base", root/"prompt.json"
    graph.package(base, args.worker)
    subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy",
                    "--prefill-rows", "16", "--skip-prompt-logits"], check=True)
    plan = json.loads(path.read_bytes())
    assert plan["prompt_tail"] == 3
    assert json.loads((base/"mapping.json").read_bytes())["terminal_query"] is True
    try:
        graph.package(root/"invalid-query", args.worker, plan=dict(plan, last_rows=["n2", "n3", "n4"]))
    except ValueError as exc:
        assert "invalid terminal suffix" in str(exc), exc
    else:
        raise AssertionError("narrowed KV history accepted")
    for bad in (0, 2, True, 5):
        try:
            graph.package(root/"invalid-tail", args.worker, plan=dict(plan, prompt_tail=bad))
        except ValueError as exc:
            assert "prompt tail" in str(exc), exc
        else:
            raise AssertionError("unsafe prompt cut accepted")
    jobs = [dict(id=str(n), model="graph", task="forward", trace=True,
                 input=dict(token_ids=list(range(n)), max_new_tokens=4)) for n in (16, 17, 32, 33)]
    wire = "".join(json.dumps(row)+"\n" for row in jobs)
    expected = None
    for enabled, narrowed, batch in ((False, False, 4), (True, False, 4), (True, True, 1), (True, True, 4)):
        dest = root/f"prompt-{enabled}-{narrowed}-{batch}"
        control = dict(plan)
        if not enabled:
            del control["prompt_tail"]
        if narrowed:
            control["last_rows"] = ["n3", "n4"]
        graph.package(dest, args.worker, plan=control, batch_size=batch)
        for flag in ("bindings", "1"):
            env = dict(os.environ, MUXRT_CACHE=str(dest/"cache"), MUXRT_POLICY="round-robin",
                       MUXRT_MEASURE_WORKER_STEPS=flag)
            data = subprocess.check_output([args.host, "run", dest/"deploy.json"], env=env,
                                           input=wire, text=True, timeout=60)
            replies = {row["id"]: row for row in map(json.loads, data.splitlines())}
            ids = [replies[job["id"]]["ok"]["token_ids"] for job in jobs]
            if expected is None:
                expected = ids
            assert ids == expected
            for name, reply in replies.items():
                count = (int(name)-1)//16 if enabled and flag == "bindings" else 0
                for i, step in enumerate(reply["trace"]):
                    ops = step["resources"]["operators"]
                    skipped = [op["node"] for op in ops if op.get("skipped_prompt_tail")]
                    assert skipped == ([3, 4] if i < count else []), (i, skipped)
                    if i >= count and step["phase"] == "prefill":
                        attention, = (op for op in ops if op.get("node") == 3)
                        expected_rows = 1 if narrowed and flag == "bindings" else min(16, int(name)-16*i)
                        assert attention["rows"] == expected_rows
                        assert attention["rhs_pages"] == i+1
    print("Prompt tail validated across mixed batches, K/V boundaries and full traces")


@torch.no_grad()
def token_batch_check(args, root):
    from .ir import Graph
    graph = Graph()
    rng = torch.Generator().manual_seed(42)
    def weight(name, size):
        data = torch.randn(size, generator=rng).bfloat16()
        return graph.weight(name, list(size), data.view(torch.uint16).numpy().tobytes())

    table = weight("table", (48, 48))
    bias = weight("position", (32, 48))
    x = graph.embedding("ids", table, 32)
    x = graph.emit("offset", "add", [bias, x])
    gate = graph.emit("gate", "silu", [x])
    y = graph.emit("positive", "relu", [x])
    z = graph.emit("product", "mul", [gate, y])
    z = graph.emit("scale", "mul", [z, bias])
    graph.emit("head", "linear", [z, table])
    base = root/"batch-base"
    graph.package(base, args.worker)
    requests = [dict(id=str(i), model="graph", task="forward", trace=True,
                     input=dict(token_ids=list(range(n)), max_new_tokens=4, trace_logits=True))
                for i, n in enumerate((3, 7, 1, 8, 9, 4, 5, 6))]
    wire = "".join(json.dumps(x)+"\n" for x in requests)
    expected = None
    for fused in (False, True):
        path = root/f"token-{fused}.json"
        subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy",
                        *([] if fused else ["--no-fusion"])], check=True)
        plan = json.loads(path.read_bytes())
        assert bool(plan.get("silu_mul")) == fused
        for width in (1, 8):
            dest = root/f"token-{fused}-{width}"
            graph.package(dest, args.worker, plan=plan, batch_size=width)
            env = dict(os.environ, MUXRT_CACHE=str(dest/"cache"), MUXRT_POLICY="round-robin",
                       MUXRT_MEASURE_WORKER_STEPS="1")
            data = subprocess.check_output([args.host, "run", dest/"deploy.json"],
                                           input=wire, text=True, env=env, timeout=60)
            rows = sorted(map(json.loads, data.splitlines()), key=lambda r: int(r["id"]))
            shared, result = set(), []
            for row, req in zip(rows, requests, strict=True):
                samples = []
                for step in row["trace"]:
                    for op in step["resources"]["operators"]:
                        if "logits" in op:
                            assert op["position"] == len(samples)
                            samples.append(op["logits"])
                        if op.get("token_requests", 0) > 1:
                            shared.add((step["phase"], op["node"]))
                assert len(samples) == len(req["input"]["token_ids"])+3
                result.append((row["id"], row["ok"], samples))
            live = {1, 3, 4, 5} if fused else {1, 2, 3, 4, 5}
            assert shared == ({(phase, i) for phase in ("prefill", "decode") for i in live}
                              if width > 1 else set()), shared
            if expected is None:
                expected = result
            assert result == expected
    print("Mixed token blocks match across serial, batched and fused pointwise operators")


def check(args, root):
    residual_blocks(args, root/"residual")
    residual_blocks(args, root/"parallel", parallel=True)
    rotary_blocks(args, root/"shared-rms", 64, shared=True)
    rotary_blocks(args, root/"mismatch", 64, mismatch=True)
    terminal_check(args, root)
    for mode in ("chain", "--no-fusion", "--pair-projections"):
        terminal_suffix_check(args, root, mode)
    token_batch_check(args, root)
    transposed_head_check(args, root)
    shared_table_check(args, root)
    gated_blocks(args, root)
    for width in (64, 128):
        rotary_blocks(args, root/f"rotary-{width}", width)
        folder = root/f"gqa-{width}"
        folder.mkdir()
        attention_blocks(args, folder, width)
        folder = root/f"sdpa-{width}"
        folder.mkdir()
        attention_blocks(args, folder, width, sdpa=True)
    capacity, vocab = 35, 37
    with torch.enable_grad():
        model = train(capacity, vocab)
    prompt = [1, 8, 15]
    ids, _ = reference(model, prompt, 33)
    assert len(set(ids)) > 16
    cases = [(prompt, 33), ([4], 1), ([0, 7], 18), (prompt, 14), (prompt+ids[:14], 19),
             (prompt+ids[:31], 2)]
    expected = [reference(model, p, n) for p, n in cases]
    assert expected[3][0] + expected[4][0] == ids
    x = torch.arange(capacity)
    pt, on = root/"lm.pt2", root/"lm.onnx"
    torch.export.save(torch.export.export(model, (x,)), pt)
    torch.onnx.export(model, (x,), on, opset_version=17, dynamo=False)
    gold = None
    for name, graph in (("torch", torch_graph(pt)), ("onnx", onnx_graph(on))):
        base = root/name
        graph.package(base, args.worker)
        result = plain(args.host, base, dict(token_ids=x.tolist()))
        full = torch.tensor(result["ok"]["values"]).reshape(capacity, vocab)
        torch.testing.assert_close(full, model(x).float(), atol=0.0078125, rtol=0.01)
        for phase in ("append", "replay"):
            dest = root/f"{name}-{phase}"
            plan = dest.with_suffix(".json")
            subprocess.run([sys.executable, "-I", args.optimizer, base, plan, "--greedy"] +
                           (["--replay"] if phase == "replay" else []), check=True)
            data = json.loads(plan.read_text())
            assert data["history"] == (["n0"] if phase == "append" else [])
            assert data.get("key_views", {}) == ({"n2": "n0"} if phase == "append" else {})
            graph.package(dest, args.worker, plan=data)
            samples, peak, turns = run(args.host, dest, cases, expected, phase)
            # A replay still needs the original prompt. Incremental execution
            # must use absolute positions even after dropping consumed IDs.
            sdk = [args.host, "stream", dest/"deploy.json", "--reuse"]
            for field, initial, chunks, final in (
                ("more_prompt", dict(token_ids=prompt, max_new_tokens=3),
                 [dict(token_ids=ids[i:i+5]) for i in range(0, 30, 5)], ids[30:]),
                ("more_generation", dict(token_ids=prompt, max_new_tokens=1, stream_delta=True),
                 [dict(max_new_tokens=1)] * 32, ids[-1:]),
            ):
                job = dict(id="chunks", model="graph", task="forward", input={**initial, field: True})
                packets = [job] + [dict(sequence=i, end=i+1 == len(chunks), data=chunk)
                                   for i, chunk in enumerate(chunks)]
                wire = "".join(json.dumps(packet)+"\n" for packet in packets)
                result = subprocess.check_output(sdk, input=wire, text=True, timeout=60)
                replies = list(map(json.loads, result.splitlines()))
                assert len(replies) == len(packets)
                for i, reply in enumerate(replies[:-1]):
                    want = (dict(accepted_tokens=len(prompt)+5*i) if field == "more_prompt" else
                            dict(position=len(prompt)+i, token_ids=ids[i:i+1]))
                    assert reply["partial"] == want, reply
                assert replies[-1]["ok"] == dict(token_ids=final)
            # A stop ends a request even if the client asked for a continuation.
            later = next(i for i, token in enumerate(ids) if token != ids[0])
            for stops, budget, want in [([], 33, ids), ([ids[0]], 1, ids[:1]),
                                        ([ids[later]], 33, ids[:later+1])]:
                row = plain(args.host, dest, dict(token_ids=prompt, max_new_tokens=budget,
                                                 stop_ids=stops, more_generation=(budget == 1)))
                assert row.get("ok") == dict(token_ids=want), row
            if gold is None:
                for stops in (1, [-1], [vocab], [1.5]):
                    row = plain(args.host, dest, dict(token_ids=prompt, max_new_tokens=2,
                                                     stop_ids=stops))
                    assert "ok" not in row and "stop" in str(row), row
                for p, n, reason in [([], 1, "token count"), ([vocab], 2, "out of vocabulary"),
                                     ([-1], 1, "out of vocabulary"), ([0], 0, "generation length"),
                                     ([0, 7], capacity, "generation length")]:
                    row = plain(args.host, dest, dict(token_ids=p, max_new_tokens=n))
                    assert "ok" not in row and reason in str(row), row
                for extra, reason in ((dict(stream_delta=1), "stream_delta"),
                                      (dict(_prompt_begin=1), "reserved prompt cursor"),
                                      (dict(_prediction_begin=1), "reserved prediction cursor")):
                    row = plain(args.host, dest, dict(token_ids=prompt, max_new_tokens=2, **extra))
                    assert reason in str(row), row
                for bad in (0, capacity+1, 1.5):
                    row = plain(args.host, dest, dict(token_ids=prompt, max_new_tokens=2, prefill_rows=bad))
                    assert "invalid request prefill_rows" in str(row), row
                # Run without sampling instrumentation, including a page crossing.
                row = plain(args.host, dest, dict(token_ids=prompt, max_new_tokens=33))
                assert row["ok"] == dict(token_ids=ids)
                gold = samples
            assert samples == gold
            if phase == "append":
                for limit in (1, 7, 16, 17, 32):
                    control, _, counts = run(args.host, dest, cases, expected, phase, limit)
                    assert control == samples
                    assert counts[-1] == {1: 35, 7: 8, 16: 4, 17: 4, 32: 3}[limit]
                assert turns[-1] == 2
                check_resume(args.host, dest, prompt, ids, samples[0])
            print(json.dumps(dict(source=name, phase=phase, peak=peak, cases=len(cases),
                                  turns=turns, positions=sum(len(t) for t in samples), distinct=len(set(ids)))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--optimizer", type=Path, required=True)
    torch.manual_seed(83)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(), Path(tmp))
