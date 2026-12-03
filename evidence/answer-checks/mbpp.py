"""Score decoded MBPP completions with the pinned dataset's original Python tests."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

from score import read_rows


RUNNER = """
import json, sys
setup, candidate, tests = json.load(sys.stdin)
namespace = {"__name__": "__main__"}
exec(setup, namespace)
exec(candidate, namespace)
for test in tests:
    exec(test, namespace)
sys.exit(42)
"""


def code(text):
    fence = re.search(r"^```(?:python|py)?[ \t]*\r?\n(.*?)^```[ \t]*$", text, re.M | re.S | re.I)
    return fence.group(1) if fence else text.strip()


def passes(image, item, candidate):
    args = ["docker", "run", "--rm", "-i", "--pull=never", "--user=65534:65534",
            "--read-only", "--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--memory=128m", "--pids-limit=32", "--cpus=1", "--log-driver=none", "--entrypoint=timeout",
            image, "-s", "KILL", "5s", "python3", "-IB", "-c", RUNNER]
    payload = [item["test_setup_code"], candidate, item["test_list"]]
    result = subprocess.run(args, input=json.dumps(payload).encode(), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    if result.returncode in (125, 126, 127):
        raise RuntimeError(f"unable to execute the scoring container ({result.returncode})")
    return result.returncode == 42


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("raw", type=Path, help="directory containing the source Parquet files")
    p.add_argument("rsi", type=Path, help="frozen samples.jsonl and sources.json directory")
    p.add_argument("output", type=Path)
    p.add_argument("arms", nargs="+", metavar="NAME=TRACE")
    p.add_argument("--image", default="edge-baselines/python:3.12-bookworm")
    args = p.parse_args()
    image = subprocess.check_output(["docker", "image", "inspect", args.image, "--format", "{{.Id}}"],
                                    text=True).strip()
    records = {}
    for arg in args.arms:
        name, file = arg.split("=", 1)
        records[name] = [r for r in read_rows(Path(file)) if r["id"].startswith("MBPP/")]
    ids = {r["id"] for r in next(iter(records.values()))}
    if not ids or any({r["id"] for r in rows} != ids for rows in records.values()):
        raise ValueError("each arm must cover the same nonempty set of MBPP questions")
    origins = {r["id"]: r["source_file"] for r in read_rows(args.rsi / "samples.jsonl") if r["id"] in ids}
    pins = {entry["file"]: entry for entry in json.loads((args.rsi / "sources.json").read_text())["upstream_files"]}
    items, hashes = {}, {}
    for filename in sorted(set(origins.values())):
        path = args.raw / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != pins[filename]["sha256"]:
            raise ValueError(f"source hash mismatch for {filename}")
        hashes[filename] = digest
        for row in pq.read_table(path).to_pylist():
            key = f"MBPP/{row['task_id']}"
            if origins.get(key) == filename:
                items[key] = row
    if items.keys() != ids:
        raise ValueError("source rows missing from the pinned files")
    for key, row in items.items():
        if not row["test_list"] or not passes(image, row, row["code"]):
            raise ValueError(f"reference program failed for {key}")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    results, cache = {}, {}
    for name, rows in records.items():
        statuses = {key: set() for key in ids}
        for r in rows:
            key = r["id"]
            generated = code(tokenizer.decode(r["token_ids"][0], skip_special_tokens=True))
            pair = key, generated
            if pair not in cache:
                cache[pair] = passes(image, items[key], generated)
            statuses[key].add("pass" if cache[pair] else "fail")
        unique = {key: next(iter(values)) if len(values) == 1 else "varied_by_repeat"
                  for key, values in sorted(statuses.items())}
        results[name] = {"counts": dict(Counter(unique.values())), "by_question": unique}
    args.output.write_text(json.dumps(dict(image=image, source_sha256=hashes,
                                           tests_per_question={key: len(row["test_list"])
                                                               for key, row in sorted(items.items())},
                                           arms=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
