"""Compare a resident group against isolated CLI runs through the service socket."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

from builders.graph.batch import sha

def call(path, request, *, timeout=240):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall((json.dumps(request) + "\n").encode())
        with s.makefile() as stream:
            return json.loads(stream.readline())


@contextmanager
def serving(host, deploy, *, env=None):
    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp)/"service.sock"
        proc = subprocess.Popen([host, "serve", deploy, sock], start_new_session=True, env=env)
        try:
            for _ in range(3000):
                if sock.exists():
                    break
                if proc.poll() is not None:
                    raise RuntimeError("service failed")
                time.sleep(.01)
            else:
                raise TimeoutError("service socket not ready")
            yield sock, proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)


def owners(sock):
    rows = call(sock, {"resources": True})["owners"]
    return sorted(row["request"] for row in rows if row["kind"] == "session")


def exercise_slots(sock, cases, drop):
    """Hold both sessions at an input boundary before admitting a third request."""
    def start(index):
        case = cases[index]
        job = case["request"]
        return dict(job, id=f"slot-{drop}-{index}",
                    input=dict(job["input"], max_new_tokens=1, more_generation=True))

    def check_open(index, reply):
        job = start(index)
        if (reply.get("id") != job["id"] or reply.get("await_input") is not True
                or reply.get("next_sequence") != 0 or reply.get("partial") != dict(
                    position=len(job["input"]["token_ids"]), token_ids=cases[index]["expected"][:1])):
            raise ValueError(f"invalid partial response {reply}")

    active = [0, 3]
    for index in active:
        check_open(index, call(sock, start(index)))
    removed = start(drop)["id"]
    replacement = 1 if drop == 0 else 2
    queued = start(replacement)
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(30)
        client.connect(str(sock))
        client.sendall((json.dumps(dict(submit=queued))+"\n").encode())
        with client.makefile() as replies:
            if json.loads(replies.readline()) != dict(id=queued["id"], accepted=True):
                raise ValueError("queue submission failed")
            before = owners(sock)
            if before != sorted(start(i)["id"] for i in active):
                raise ValueError("queue changed active owners")
            if call(sock, {"cancel": removed}).get("cancel_requested") is not True:
                raise ValueError("cancellation rejected")
            check_open(replacement, json.loads(replies.readline()))
    active[active.index(drop)] = replacement
    after = owners(sock)
    if after != sorted(start(i)["id"] for i in active):
        raise ValueError("unexpected session after cancellation")
    chunk = dict(sequence=0, end=True, data=dict(max_new_tokens=len(cases[0]["expected"])-1))
    late = call(sock, dict(append_input=removed, chunk=chunk))
    if "error" not in late or owners(sock) != after:
        raise ValueError("cancelled request still writable")

    def resume(i):
        key = start(i)["id"]
        reply = call(sock, dict(append_input=key, chunk=chunk))
        if reply.get("id") != key or reply.get("ok", {}).get("token_ids") != cases[i]["expected"]:
            raise ValueError(f"continuation mismatch for {key}")
        return reply["ok"]["token_ids"]

    with ThreadPoolExecutor(2) as clients:
        outputs = dict(zip(after, clients.map(resume, sorted(active)), strict=True))
    remaining = owners(sock)
    if remaining:
        raise ValueError("completed sessions still bound")
    return dict(before=before, cancelled=removed, queued=queued["id"], after=after,
                late_error=late["error"], outputs=outputs, remaining=remaining)


def exercise(host, group, sources, decode=16):
    package = group/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    tasks = manifest["tasks"]
    prompts = [dict(token_ids=list(range(1024, 1024+n)), max_new_tokens=decode+1) for n in (32, 64)]
    mapping = json.loads((group/"mapping.json").read_bytes())["members"]
    cases = []
    for source, task in zip(sources, tasks, strict=True):
        for filename, field in (("muxrt_model.json", "manifest"), ("weights.bin", "weights"), ("worker", "worker")):
            if sha(source/"package"/filename) != mapping[task][field+"_sha256"]:
                raise ValueError("isolated reference differs from group source")
        for prompt in prompts:
            request = dict(id=str(len(cases)), model="graph", task="forward", input=prompt)
            result = subprocess.run([host, "run", source/"deploy.json"], check=True, text=True,
                                    input=json.dumps(request)+"\n", stdout=subprocess.PIPE, timeout=90)
            cases.append(dict(request=dict(request, model=manifest["model"], task=task),
                              expected=json.loads(result.stdout)["ok"]["token_ids"]))
    with serving(host, group/"deploy.json") as (sock, _):
        for bad in (dict(task="unknown"), dict(input=dict(token_ids=[-1], max_new_tokens=1))):
            if "error" not in call(sock, dict(cases[0]["request"], id="bad", **bad)):
                raise ValueError("invalid request accepted")
        with ThreadPoolExecutor(4) as clients:
            def submit(c):
                return call(sock, dict(c["request"], trace=True))
            mixed = [dict(cases[i], request=dict(cases[i]["request"], id=f"mixed-{i}"))
                     for i in (0, 3)]
            results = list(clients.map(submit, cases))
            results.extend(clients.map(submit, mixed))
            cases.extend(mixed)
        for case, response in zip(cases, results, strict=True):
            if response.get("ok", {}).get("token_ids") != case["expected"]:
                raise ValueError(str(response)[:350])
            case["actual"] = response["ok"]["token_ids"]
            case["turns"] = [e["turn"] for e in response["trace"]]
        slots = [exercise_slots(sock, cases, i) for i in (0, 3)]
    return dict(source_mappings=[sha(source/"mapping.json") for source in sources],
                slots=slots, host_sha256=sha(host), worker_sha256=sha(package/"worker"),
                manifest_sha256=sha(package/"muxrt_model.json"), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("group", type=Path)
    parser.add_argument("sources", type=Path, nargs=2)
    parser.add_argument("--decode", type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    print(json.dumps(exercise(args.host, args.group, args.sources, args.decode), indent=2))
