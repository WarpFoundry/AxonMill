"""Trace third cached decode steps on the short panel of an existing Bonsai run."""
import argparse
import json
import os
from pathlib import Path
import shutil
import uuid

from axonmill.measure import endpoints, exchange


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    packages = []
    for name in ("dense", "packed"):
        package = work / name
        shutil.copytree(args.study / name, package, copy_function=os.link)
        shutil.copyfile(Path(__file__).with_name("trace_worker.py"), package / "trace_worker.py")
        manifest = package / "muxrt_model.json"
        spec = json.loads(manifest.read_text())
        manifest.unlink()
        spec["files"].append("trace_worker.py")
        spec["entrypoint"] = "trace_worker:build"
        manifest.write_text(json.dumps(spec))
        packages.append(package)
    rows = [json.loads(line)["input_ids"] for line in
            (args.study / "panels/search-short.jsonl").read_text().splitlines()]
    with endpoints(os.environ["MUXRT_BIN"], packages, os.environ["WORKER_PYTHON"],
                   work / "cache", work, 1152, native=True,
                   worker_env={"BONSAI_TRACE_DIR": str(work),
                               "BONSAI_TRACE_LIB": os.environ["BONSAI_TRACE_LIB"]}) as sock:
        for batch in (1, 4):
            for repeat in range(4):
                for name in (("dense", "packed") if repeat % 2 == 0 else ("packed", "dense")):
                    payload = dict(input_ids=rows[:batch], output_tokens=6)
                    if repeat:
                        payload["trace_id"] = f"{name}-b{batch}-r{repeat}"
                    exchange(sock, dict(model=name, id=uuid.uuid4().hex, task="rsi-generate", input=payload))


if __name__ == "__main__":
    main()
