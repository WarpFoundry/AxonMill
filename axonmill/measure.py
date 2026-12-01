"""Serve RSI's HTTP protocol by dispatching every request through a MuxRT Unix socket."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
import uuid


def exchange(path, request):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as conn:
        conn.settimeout(240)
        conn.connect(str(path))
        conn.sendall(json.dumps(request,separators=(",",":")).encode()+b"\n")
        with conn.makefile("rb") as stream:
            reply=json.loads(stream.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


@contextmanager
def endpoints(binary, packages, worker_python, cache, directory):
    deployment=directory/"deployment.json"
    deployment.write_text(json.dumps({"models":[dict(path=str(p.resolve()),prewarm=False) for p in packages]}))
    names=[json.loads((p/"muxrt_model.json").read_text())["model"] for p in packages]
    with TemporaryDirectory(prefix="axonmill-") as ipc, (directory/"muxrt.log").open("w") as log:
        path=Path(ipc)/"mux.sock"
        env=dict(os.environ,MUXRT_MODEL_PYTHON=str(worker_python),MUXRT_CACHE=str(cache.resolve()))
        proc=subprocess.Popen([str(binary),"serve",str(deployment),str(path)],env=env,stdout=log,stderr=log)
        class Bridge(BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    role, task=self.path.strip("/").split("/")
                    name=names[["base","candidate"].index(role)]
                    task={"score":"rsi-score","generate":"rsi-generate"}[task]
                    payload=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    reply=exchange(path,dict(id=uuid.uuid4().hex,model=name,task=task,input=payload))
                    data=json.dumps(reply["ok"],separators=(",",":"),allow_nan=False).encode()
                    self.send_response(200)
                except Exception as exc:
                    data=str(exc).encode()
                    print(f"bridge: {exc}",file=log,flush=True)
                    self.send_response(500)
                self.send_header("Content-Length",str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            def log_message(self,*args):
                pass
        try:
            until=time.monotonic()+160
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"MuxRT exited; see {log.name}")
                try:
                    snapshot=exchange(path,{"instances":True})
                    break
                except (OSError,ValueError):
                    if time.monotonic()>until:
                        raise TimeoutError("MuxRT startup timed out")
                    time.sleep(.05)
            with HTTPServer(("127.0.0.1",0),Bridge) as http:
                thread=Thread(target=http.serve_forever,daemon=True)
                thread.start()
                try:
                    yield f"http://127.0.0.1:{http.server_port}"
                    (directory/"instances.json").write_text(json.dumps(exchange(path,{"instances":True}),indent=2))
                finally:
                    http.shutdown()
                    thread.join()
        finally:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def evaluate(settings, base, candidate, data, directory):
    directory.mkdir(parents=True)
    root=Path(settings["rsi"])
    with endpoints(settings["muxrt"],[base,candidate],settings["worker_python"],Path(settings["cache"]),directory) as url:
        models={role:dict(quality=dict(kind="score",url=f"{url}/{role}/score"),
                          speed=dict(kind="engine",url=f"{url}/{role}/generate")) for role in ("base","candidate")}
        profile=dict(tasks=["quality","speed"],base="base",candidate="candidate",models=models,
                     datasets=data["datasets"],quality=dict(datasets=["quality"],scope="all",k=127),
                     speed=dict(datasets=data["speed_sets"],warmup_datasets={s:"warm" for s in data["speed_sets"]},
                                batches=[1],repeats=data["repeats"],output_tokens=data["output_tokens"]))
        config=directory/"rsi.json"
        config.write_text(json.dumps(profile,indent=2))
        with (directory/"rsi.log").open("w") as log:
            subprocess.run([sys.executable,root/"evaluate.py","--config",config,"--output",directory/"evaluation"],
                           stdout=log,stderr=log,check=True)
    return json.loads((directory/"evaluation/report.json").read_text())
