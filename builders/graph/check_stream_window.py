"""Check grouped direct streams across page boundaries and invalid predictions."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import torch

from . import batch, group, routes
from .ir import Graph
from .wire import channel, receive


def package(root, workers, optimizer, poison=None, *, block=128, flags=(), contiguous=False):
    root.mkdir()
    graph = Graph()
    eye = torch.eye(64, dtype=torch.bfloat16)
    table = eye.roll(1, dims=1)
    if poison is not None:
        table[poison] = float("nan")

    def weight(name, value):
        return graph.weight(name, [64, 64], value.view(torch.uint16).numpy().tobytes())

    x = graph.embedding("ids", weight("embedding", table), 128)
    graph.emit("scores", "linear", [x, weight("head", eye)])
    base, path = root/"base", root/"plan.json"
    graph.package(base, workers[0])
    subprocess.run([sys.executable, "-I", optimizer, base, path, "--greedy", "--prefill-rows", str(block), *flags], check=True, stdout=subprocess.DEVNULL)
    plan = json.loads(path.read_bytes())
    if contiguous:
        plan["contiguous_history"] = True
    for i, worker in enumerate(workers):
        graph.package(root/str(i), worker, plan=plan)
    return [root/str(i)/"deploy.json" for i in range(len(workers))]


def job(index, count, more=False):
    return dict(id=str(index), model="graph", task="forward",
                input=dict(token_ids=[0], max_new_tokens=count, more_generation=more))


def check_shared(root, host, worker, optimizer):
    # One prompt length selects the second plan. Check both sides of the
    # route and both tasks of the resident deployment under the same fence.
    base = package(root/"long", [worker], optimizer)[0].parent
    short = package(root/"short", [worker], optimizer, block=16)[0].parent
    info = batch.decoder_pair((base, short), 2)
    memory = max(info["session_mib"])
    policy = dict(info, schema="decoder-shared-lengths-v1", lengths=[2],
                  total_session_mib=memory, max_session_mib=memory,
                  host_sha256=batch.sha(host), hardware=routes.hardware(host))
    route = routes.package(policy, host, base, short, root/"route", memory, diagnostic=True)
    group.group([base, short], root/"group", ["left", "right"], worker)
    checked = 0
    for deploy, model, tasks in ((route, "graph", ["forward", "forward"]),
                                 (root/"group/deploy.json", "graph-group", ["left", "right"])):
        with channel([host, "stream", deploy, "--reuse", "--turns", "16"]) as proc:
            for i, task in enumerate(tasks):
                request = job(i, 35)
                request.update(model=model, task=task)
                request["input"]["token_ids"] = list(range(i+1))
                proc.stdin.write((json.dumps(request)+"\n").encode())
                proc.stdin.flush()
                reply, _ = receive(proc)
                if reply != dict(ok=dict(token_ids=list(range(i+1, i+36)))):
                    raise ValueError("shared stream prediction mismatch")
                checked += 1
    return checked


def check_prompt_blocks(root, host, worker, optimizer):
    """Exercise prompt boundaries, invalid first predictions and multi-page reads."""
    checked = rejected = 0
    for mode, flags in (("full", ["--all-logits"]), ("last", []), ("skip", ["--skip-prompt-logits"]),
                        ("joined", ["--skip-prompt-logits", "--coalesce-rows", "16"])):
        deploy, = package(root/mode, [worker], optimizer, block=16, flags=flags, contiguous=mode == "skip")
        bad, = package(root/(mode+"-poison"), [worker], optimizer, poison=7, block=16, flags=flags)
        for turns in (1, 16):
            with channel([host, "stream", deploy, "--reuse", "--turns", str(turns)]) as proc:
                def expect(row, expected):
                    proc.stdin.write((json.dumps(row)+"\n").encode())
                    proc.stdin.flush()
                    reply, _ = receive(proc)
                    if reply != expected:
                        raise ValueError((mode, turns, expected, reply))
                for delta in (False, True):
                    start = job("prompt", 1)
                    start["input"].update(token_ids=[2]*19, more_prompt=True, stream_delta=delta)
                    expect(start, dict(partial=dict(accepted_tokens=19)))
                    expect(dict(sequence=0, end=True, data=dict(token_ids=[0]*15)), dict(ok=dict(token_ids=[1])))
                    generate = job("generate", 18, True)
                    generate["input"].update(token_ids=[0]*34, stream_delta=delta)
                    expect(generate, dict(partial=dict(position=51, token_ids=list(range(1, 19)))))
                    expect(dict(sequence=0, end=True, data=dict(max_new_tokens=17)),
                           dict(ok=dict(token_ids=list(range(19 if delta else 1, 36)))))
                    checked += 2
                    if mode == "joined":
                        # Several unaligned chunks reuse the same cached profile.
                        initial = job("joined", 20)
                        initial["input"].update(token_ids=[3]*5, more_prompt=True, stop_ids=[9])
                        expect(initial, dict(partial=dict(accepted_tokens=5)))
                        for sequence in range(3):
                            expect(dict(sequence=sequence, end=False, data=dict(token_ids=[4]*16)),
                                   dict(partial=dict(accepted_tokens=5+16*(sequence+1))))
                        expect(dict(sequence=3, end=True, data=dict(token_ids=[5]*16)),
                               dict(ok=dict(token_ids=[6, 7, 8, 9])))
                        checked += 1
            # Full logits must reject an invalid interior row even if the
            # final one is valid. Narrowed blocks predict only their last ID.
            cases = [([0, 7], 1), ([0, 7], 18)]
            if mode == "full":
                cases.append(([7, 0], 1))
            for prompt, count in cases:
                row = job("poison", count)
                row["input"]["token_ids"] = prompt
                result = subprocess.run([host, "stream", bad, "--reuse", "--turns", str(turns)],
                                        input=json.dumps(row)+"\n", text=True, capture_output=True, timeout=30)
                if not result.returncode or result.stdout or "nonfinite generation logits" not in result.stderr:
                    raise ValueError((mode, turns, prompt, result.stdout, result.stderr))
                rejected += 1
    return dict(checked=checked, rejected=rejected)


def check(root, host, workers, optimizer):
    deployments = package(root/"valid", workers, optimizer)
    samples = []
    for index in (0, 1, 1, 0):
        cmd = [host, "stream", deployments[index], "--reuse", "--turns", "16"]
        with channel(cmd) as proc:
            def exchange(row, expected):
                proc.stdin.write((json.dumps(row)+"\n").encode())
                proc.stdin.flush()
                reply, _ = receive(proc)
                if reply != expected:
                    raise ValueError((reply, expected))
            ids = [(i+1)%64 for i in range(96)]
            exchange(job("a", 14, True), dict(partial=dict(position=14, token_ids=ids[:14])))
            exchange(dict(sequence=0, end=False, data=dict(max_new_tokens=19)),
                     dict(partial=dict(position=33, token_ids=ids[:33])))
            exchange(dict(sequence=1, end=True, data=dict(max_new_tokens=63)), dict(ok=dict(token_ids=ids)))
            warm = perf_counter_ns()
            while perf_counter_ns()-warm < 200_000_000:
                exchange(job("warm", 96), dict(ok=dict(token_ids=ids)))
            times = []
            for i in range(128):
                start = perf_counter_ns()
                exchange(job(i, 96), dict(ok=dict(token_ids=ids)))
                times.append(perf_counter_ns()-start)
            samples.append(dict(worker=index, latency_ns=times))
    errors = []
    for position in (1, 8, 16, 17, 18):
        deploy, = package(root/f"bad-{position}", workers[:1], optimizer, position)
        for turns in (1, 16):
            for count in (position+1, 45):
                result = subprocess.run([host, "stream", deploy, "--reuse", "--turns", str(turns)],
                                        input=json.dumps(job("bad", count))+"\n", text=True,
                                        capture_output=True, timeout=30)
                if not result.returncode or result.stdout or "nonfinite generation logits" not in result.stderr:
                    raise ValueError((position, turns, count, result.stdout, result.stderr))
                errors.append(dict(position=position, turns=turns, count=count))
    return dict(samples=samples, rejected=errors, prompts=check_prompt_blocks(root, host, workers[0], optimizer),
                shared=check_shared(root, host, workers[0], optimizer))


if __name__ == "__main__":
    host, current, previous, optimizer = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(tmp), host, [current, previous], optimizer)))
