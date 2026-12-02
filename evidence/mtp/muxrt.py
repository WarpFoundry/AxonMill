"""Stage an optional native Qwen3.5 MTP plugin and record resident MuxRT timings."""
import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter_ns
import uuid

from axonmill.controller import save
from axonmill.measure import endpoints, exchange
from axonmill.source import link
from axonmill.runtime import __path__ as runtime_path


def stage(package, dest, width, capacity, strategy, capture_draft, resident_target):
    shutil.copytree(package, dest, copy_function=link)
    manifest = json.loads((dest / "muxrt_model.json").read_bytes())
    strategy = strategy or ("compact" if capacity else "snapshots")
    modules = ["qwen35_mtp.py", "speculative_gdn.py"]
    if capacity:
        modules.append("speculative_graph.py")
    if resident_target:
        modules.extend(["hybrid_verifier.py", "dense_verifier.py"])
    if capture_draft:
        modules.append("qwen35_mtp_graph.py")
    if strategy == "compact":
        modules.append("speculative_gdn_fast.py")
    for name in modules:
        shutil.copyfile(Path(runtime_path[0]) / name, dest / name)
        manifest["files"].append(name)
    target = manifest["targets"]["cuda"]
    target["speculative_decoding"] = dict(entrypoint="qwen35_mtp:bind", options={"draft_tokens": width, "graph_capacity": capacity, "gdn_strategy": strategy, "capture_draft": capture_draft, "resident_target": resident_target})
    target.setdefault("plugin_warmups", {})["speculative_decoding"] = {}
    save(dest / "muxrt_model.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "panel", "output", "muxrt", "worker_python", "cache"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--gdn-strategy", choices=("snapshots", "compact"))
    parser.add_argument("--resident-target", action="store_true")
    parser.add_argument("--capture-draft", action="store_true")
    parser.add_argument("--graph-capacity", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    package = args.package
    if args.width:
        package = args.output / "package"
        stage(args.package, package, args.width, args.graph_capacity, args.gdn_strategy, args.capture_draft, args.resident_target)
    rows = [json.loads(line) for line in args.panel.read_text().splitlines()]
    model = json.loads((package / "muxrt_model.json").read_bytes())["model"]
    with endpoints(args.muxrt, [package], args.worker_python, args.cache,
                   args.output, 1280, native=True) as sock:

        def generate(row):
            request = dict(id=uuid.uuid4().hex, model=model, task="rsi-generate",
                           input=dict(input_ids=row["input_ids"], output_tokens=args.tokens))
            start = perf_counter_ns()
            out = exchange(sock, request)["ok"]
            elapsed = (perf_counter_ns()-start)/1e9
            if out["input_tokens"] != list(map(len, row["input_ids"])) or out["output_tokens"] != [args.tokens]:
                raise ValueError("target processed a different token budget")
            counters = {k: out[k] for k in ("accepted_tokens", "proposed_tokens",
                                            "verification_steps", "verification_tokens") if k in out}
            if args.width and not counters:
                raise ValueError("speculation did not run")
            return dict(token_ids=out["token_ids"], elapsed_s=elapsed, **counters)

        generate(rows[0])
        with (args.output / "trials.jsonl").open("x") as stream:
            for repeat in range(args.repeats):
                for row in rows:
                    stream.write(json.dumps(dict(**row, repeat=repeat, **generate(row))) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
