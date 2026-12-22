"""Read one timed stream reply and validate grouped decoder outputs."""
from contextlib import contextmanager
import json
import os
import select
import subprocess
from time import monotonic, perf_counter_ns

from .batch import digest


def _chunk(proc, deadline):
    remaining = deadline - monotonic()
    if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
        raise TimeoutError("engine response")
    return os.read(proc.stdout.fileno(), 65536)


@contextmanager
def channel(command, *, shutdown=30, **options):
    """Own a binary JSON-lines process through its last reply and clean EOF."""
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, **options) as proc:
        proc.pending = bytearray()
        try:
            yield proc
            proc.stdin.close()
            deadline = monotonic() + shutdown
            if proc.pending or _chunk(proc, deadline):
                raise RuntimeError("unexpected trailing engine output")
            status = proc.wait(timeout=max(0, deadline - monotonic()))
            if status:
                raise RuntimeError(f"engine exited with status {status}")
        finally:
            if proc.poll() is None:
                proc.kill()


def read_line(proc, timeout=120):
    """Keep coalesced replies and bound the whole frame, including partial reads."""
    deadline = monotonic() + timeout
    data = proc.pending
    end = data.find(b"\n")
    while end < 0:
        chunk = _chunk(proc, deadline)
        if not chunk:
            raise RuntimeError("engine exited before complete reply")
        start = len(data)
        data.extend(chunk)
        end = data.find(b"\n", start)
    stamp = perf_counter_ns()
    line = data[:end]
    del data[:end+1]
    return line, stamp


def receive(proc, timeout=120):
    line, stamp = read_line(proc, timeout)
    return json.loads(line), stamp


def outputs(rows, size, count):
    ids = {r["id"]: r["ok"]["token_ids"] for r in rows}
    if (len(rows) != size or set(ids) != {str(i) for i in range(size)}
            or any(not isinstance(tokens, list) or len(tokens) != count
                   or any(type(token) is not int or token < 0 for token in tokens)
                   for tokens in ids.values())):
        raise ValueError("missing or incomplete request")
    return digest(ids)
