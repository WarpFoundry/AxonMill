"""Stage an optional native Qwen3.5 MTP plugin and record resident MuxRT timings."""
import argparse
import json
import math
from pathlib import Path
import shutil
from time import perf_counter_ns
import uuid

from axonmill.controller import save
from axonmill.measure import endpoints, exchange
from axonmill.source import link
from axonmill.runtime import __path__ as runtime_path


def stage(package, dest, args):
    shutil.copytree(package, dest, copy_function=link)
    manifest = json.loads((dest / "muxrt_model.json").read_bytes())
    strategy = args.gdn_strategy or "snapshots"
    modules = ["qwen35_mtp.py", "speculative_gdn.py"]
    if args.graph_capacity:
        modules.append("speculative_graph.py")
    resident_draft = getattr(args, "resident_draft", False)
    if resident_draft and not args.resident_target:
        modules.append("dense_verifier.py")
    if args.resident_target:
        modules.extend(["hybrid_verifier.py", "dense_verifier.py"])
    int4 = getattr(args, "draft_int4", None)
    vocab = int4 or args.draft_int8
    precision = "int4" if int4 else "int8"
    vocab_file = f"draft-vocab-{precision}.safetensors"
    if vocab:
        modules.extend(["mtp_draft_vocab.py", "int8_decode.py"])
        for name in (vocab_file, "libint8_decode.so"):
            link(vocab / name, dest / name)
            manifest["files"].append(name)
    if args.norm:
        modules.extend(["norm.py", "graph_norm.py", "qwen35_norm.py"])
    if args.pack_parallel:
        modules.append("grouped.py")
    if args.pack_mlp:
        modules.extend(["projections.py", "mlp_contract.py"])
    if args.capture_draft:
        modules.extend(["draft_chain_graph.py", "qwen35_mtp_graph.py"])
    if strategy == "compact":
        modules.append("speculative_gdn_fast.py")
    for name in modules:
        # The base package is hardlinked. Detach an operator before replacing it.
        (dest / name).unlink(missing_ok=True)
        shutil.copyfile(Path(runtime_path[0]) / name, dest / name)
        if name not in manifest["files"]:
            manifest["files"].append(name)
    target = manifest["targets"]["cuda"]
    if vocab:
        bytes_on_disk = (dest / vocab_file).stat().st_size
        target["resident_mib"]["$device"] += 1 + math.ceil(bytes_on_disk / (1 << 20))
    options = dict(draft_tokens=args.width, graph_capacity=args.graph_capacity, gdn_strategy=strategy,
                   capture_draft=args.capture_draft, resident_target=args.resident_target, resident_draft=resident_draft,
                   rounds_per_step=args.rounds_per_step, slice_ms=args.slice_ms, norm=args.norm,
                   draft_vocab_precision=precision if vocab else "bf16",
                   pack_mlp=args.pack_mlp, pack_parallel=args.pack_parallel,
                   direct_graph_projections=args.direct_projections, pad_tail=args.pad_tail)
    target["speculative_decoding"] = dict(entrypoint="qwen35_mtp:bind", options=options)
    target.setdefault("plugin_warmups", {})["speculative_decoding"] = {}
    save(dest / "muxrt_model.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "panel", "output", "muxrt", "worker_python", "cache"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--gdn-strategy", choices=("snapshots", "snapshots_direct_history", "compact"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--draft-int8", type=Path)
    group.add_argument("--draft-int4", type=Path)
    parser.add_argument("--norm", choices=("affine", "reduce"))
    parser.add_argument("--rounds-per-step", type=int, default=1)
    parser.add_argument("--slice-ms", type=float, default=32)
    parser.add_argument("--pack-parallel", action="store_true")
    parser.add_argument("--pack-mlp", action="store_true")
    parser.add_argument("--direct-projections", action="store_true")
    parser.add_argument("--pad-tail", action="store_true")
    parser.add_argument("--resident-draft", action="store_true")
    parser.add_argument("--resident-target", action="store_true")
    parser.add_argument("--capture-draft", action="store_true")
    parser.add_argument("--graph-capacity", type=int, default=0)
    parser.add_argument("--measure-decode", action="store_true")
    parser.add_argument("--stop-id", type=int, action="append", default=[])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--warm-panel", action="store_true")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.measure_decode and not args.width:
        parser.error("this timer requires the native MTP profile")
    args.output.mkdir(parents=True)
    package = args.package
    if args.width:
        package = args.output / "package"
        stage(args.package, package, args)
    rows = [json.loads(line) for line in args.panel.read_text().splitlines()]
    model = json.loads((package / "muxrt_model.json").read_bytes())["model"]
    with endpoints(args.muxrt, [package], args.worker_python, args.cache,
                   args.output, 1280, native=True) as sock:

        def generate(row):
            request = dict(id=uuid.uuid4().hex, model=model, task="rsi-generate",
                           input=dict(input_ids=row["input_ids"], output_tokens=args.tokens))
            if args.stop_id:
                request["input"]["stop_ids"] = args.stop_id
            if args.measure_decode:
                request["input"]["measure_decode"] = True
            start = perf_counter_ns()
            out = exchange(sock, request)["ok"]
            end = perf_counter_ns()
            elapsed = (end-start)/1e9
            tokens, = out["token_ids"]
            valid_length = len(tokens) == args.tokens or (0 < len(tokens) < args.tokens and tokens[-1] in args.stop_id)
            if (out["input_tokens"] != list(map(len, row["input_ids"])) or
                    out["output_tokens"] != [len(tokens)] or not valid_length or
                    any(token in args.stop_id for token in tokens[:-1])):
                raise ValueError("target processed a different token budget")
            counters = {k: out[k] for k in ("accepted_tokens", "proposed_tokens",
                                            "verification_steps", "verification_tokens", "slice_ms", "slice_rounds") if k in out}
            if args.measure_decode:
                first = out["decode_started_ns"]
                count = len(out["token_ids"][0]) - 1
                if not start <= first <= end:
                    raise ValueError("MTP first token outside the request time window")
                counters.update(decode_tokens=count, decode_elapsed_s=(end-first)/1e9 if count else 0)
            if args.width and not counters:
                raise ValueError("speculation did not run")
            return dict(token_ids=out["token_ids"], elapsed_s=elapsed, prefill_s=out["prefill_s"],
                        decode_s=out["decode_s"], **counters)

        for row in rows if args.warm_panel else rows[:args.warmup]:
            generate(row)
        with (args.output / "trials.jsonl").open("x") as stream:
            for repeat in range(args.repeats):
                for row in rows:
                    stream.write(json.dumps(dict(**row, repeat=repeat, **generate(row))) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
