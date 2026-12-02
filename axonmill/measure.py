"""Manage MuxRT evaluation workers and their request endpoints."""

from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid
from .telemetry import monitor


def exchange(path, request):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(240)
        conn.connect(str(path))
        conn.sendall(json.dumps(request, separators=(",", ":")).encode() + b"\n")
        with conn.makefile("rb") as stream:
            reply = json.loads(stream.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


@contextmanager
def http_bridge(path, names, directory, log):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    class Bridge(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                role, task = self.path.strip("/").split("/")
                name = names[["base", "candidate"].index(role)]
                task = {"score": "rsi-score", "generate": "rsi-generate"}[task]
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                started = time.time_ns()
                reply = exchange(
                    path,
                    dict(id=uuid.uuid4().hex, model=name, task=task, input=payload),
                )
                if task == "rsi-generate":
                    with (directory / "speed-windows.jsonl").open("a") as events:
                        events.write(
                            json.dumps(
                                dict(
                                    role=role,
                                    start_ns=started,
                                    end_ns=time.time_ns(),
                                    input_tokens=reply["ok"]["input_tokens"],
                                    output_tokens=reply["ok"]["output_tokens"],
                                    prefill_s=reply["ok"]["prefill_s"],
                                    decode_s=reply["ok"]["decode_s"],
                                    token_ids=reply["ok"]["token_ids"],
                                )
                            )
                            + "\n"
                        )
                data = json.dumps(
                    reply["ok"], separators=(",", ":"), allow_nan=False
                ).encode()
                self.send_response(200)
            except Exception as exc:
                data = str(exc).encode()
                print(f"bridge: {exc}", file=log, flush=True)
                self.send_response(500)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Bridge) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()
            thread.join()


@contextmanager
def endpoints(
    binary,
    packages,
    worker_python,
    cache,
    directory,
    outside,
    native=False,
    worker_env=None,
    profile=None,
):
    deployment = directory / "deployment.json"
    visible = (worker_env or {}).get(
        "CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "")
    )
    device = f"cuda:{visible}" if visible.startswith("GPU-") and "," not in visible else None
    rows = []
    for package in packages:
        row = dict(path=str(package.resolve()), prewarm=False, outside_pool_mib=outside)
        if profile is not None:
            row["profile"] = profile
        if device:
            row["device"] = device
        rows.append(row)
    deployment.write_text(json.dumps({"models": rows}))
    names = [
        json.loads((p / "muxrt_model.json").read_text())["model"] for p in packages
    ]
    with (
        TemporaryDirectory(prefix="axonmill-") as ipc,
        (directory / "muxrt.log").open("w") as log,
    ):
        path = Path(ipc) / "mux.sock"
        env = dict(
            os.environ,
            MUXRT_MODEL_PYTHON=str(worker_python),
            MUXRT_CACHE=str(cache.resolve()),
            **(worker_env or {}),
        )
        proc = subprocess.Popen(
            [str(binary), "serve", str(deployment), str(path)],
            env=env,
            stdout=log,
            stderr=log,
        )

        try:
            until = time.monotonic() + 160
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"MuxRT exited; see {log.name}")
                try:
                    snapshot = exchange(path, {"instances": True})
                    break
                except (OSError, ValueError):
                    if time.monotonic() > until:
                        raise TimeoutError("MuxRT startup timed out")
                    time.sleep(0.05)
            plan_ids = list(snapshot["instances"])
            for name in names:
                (plan,) = [plan for plan in plan_ids if plan.startswith(name + "@")]
                if device and not plan.endswith("@" + device):
                    raise RuntimeError(f"MuxRT selected {plan} for requested device {device}")
                subprocess.run(
                    [str(binary), "start", str(path), plan],
                    stdout=log,
                    stderr=log,
                    timeout=240,
                    check=True,
                )
            endpoint = nullcontext(path) if native else http_bridge(path, names, directory, log)
            with endpoint as address:
                yield address
                (directory / "instances.json").write_text(
                    json.dumps(exchange(path, {"instances": True}), indent=2)
                )
        finally:
            # Release all fixed grants before the next comparison samples free memory.
            if proc.poll() is None and path.exists():
                try:
                    for plan in exchange(path, {"instances": True})["instances"]:
                        exchange(path, {"stop_model": plan})
                    limit = time.monotonic() + 30
                    while time.monotonic() < limit:
                        states = exchange(path, {"instances": True})["instances"]
                        if all(
                            r["state"] in ("unloaded", "backoff")
                            for r in states.values()
                        ):
                            break
                        time.sleep(0.05)
                except (OSError, RuntimeError, ValueError):
                    pass
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def evaluate(settings, base, candidate, data, directory):
    directory.mkdir(parents=True)
    root = Path(settings["rsi"])
    with endpoints(
        settings["muxrt"],
        [base, candidate],
        settings["worker_python"],
        Path(settings["cache"]),
        directory,
        settings.get("outside_pool_mib", 1280),
        native=True,
    ) as sock:
        models = {}
        for role, package in (("base", base), ("candidate", candidate)):
            model = json.loads((package / "muxrt_model.json").read_text())["model"]
            models[role] = {
                task: dict(kind=kind, socket=str(sock), model=model)
                for task, kind in (("quality", "score"), ("speed", "engine"))
            }
        profile = dict(
            tasks=["speed"] if settings.get("fidelity_panel") else ["quality", "speed"],
            base="base",
            candidate="candidate",
            models=models,
            datasets=data["datasets"],
            quality=dict(
                datasets=["quality"],
                scope="answer" if "answer_window" in data["datasets"].get("quality", {}) else "all",
                k=127,
            ),
            speed=dict(
                datasets=data["speed_sets"],
                warmup_datasets={s: "warm" for s in data["speed_sets"]},
                batches=data.get("batches", [1]),
                record_windows=True,
                repeats=data["repeats"],
                output_tokens=data["output_tokens"],
            ),
        )
        config = directory / "rsi.json"
        config.write_text(json.dumps(profile, indent=2))
        with (directory / "rsi.log").open("w") as log, monitor(directory):
            subprocess.run(
                [
                    sys.executable,
                    root / "evaluate.py",
                    "--config",
                    config,
                    "--output",
                    directory / "evaluation",
                ],
                stdout=log,
                stderr=log,
                check=True,
            )
    (directory / "evaluation/speed-windows.jsonl").replace(directory / "speed-windows.jsonl")
    return json.loads((directory / "evaluation/report.json").read_text())
