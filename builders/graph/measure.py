"""Measure static regions or incremental decoder deployments on the same device in both launch orders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import stat
from pathlib import Path
import tempfile
from threading import Event
from time import perf_counter_ns

from .batch import decoder_identity, digest, inspect_pair, placement_state, sha, static_identity
from .device import CudaDevice
from .native import collapse
from .libraries import hashes
from .wire import channel, receive
from . import graph_bursts
from axonmill.compilers import check_panel


def graph(folder):
    manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
    return manifest["targets"]["cuda"]["worker_options"]["graph"]


def stream_variants(artifacts):
    """Only the direct stream options may vary in a profile comparison."""
    if not any("direct_stream" in row for row in artifacts.values()):
        return False
    profiles = set()
    for row in artifacts.values():
        if "direct_stream" not in row or dict(row, direct_stream=None) != dict(artifacts["original"], direct_stream=None):
            raise ValueError("stream profiles require identical graph packages")
        profiles.add(digest(row["direct_stream"]))
    if len(profiles) != len(artifacts):
        raise ValueError("duplicate stream profile")
    return True


def inspect(folders):
    artifacts = {k: static_identity(f) for k, f in folders.items()}
    if stream_variants(artifacts):
        return artifacts
    base = artifacts["original"]
    original = graph(folders["original"])
    sources = json.loads((folders["original"]/"mapping.json").read_bytes())["sources"]
    if len({digest(v) for v in artifacts.values()}) != len(folders):
        raise ValueError("expected distinct candidates")
    retained = hashes(base) if base["library_sha256"] else []
    if retained and any(hashes(a)[:len(retained)] != retained for a in artifacts.values()):
        raise ValueError("changed library for retained native calls")
    for name, artifact in artifacts.items():
        if name == "original":
            continue
        folder = folders[name]
        plan = json.loads((folder/"mapping.json").read_bytes())["native_plan"]
        expected, _ = collapse(original, sources, plan)
        if (artifact["worker_sha256"] != base["worker_sha256"]
                or artifact["weights_sha256"] != base["weights_sha256"]
                or plan["weights_sha256"] != base["weights_sha256"]
                or hashes(artifact) != hashes(plan)
                or digest(expected) != digest(graph(folder))):
            raise ValueError("candidate does not implement the offered regions on the same base")
    return artifacts


def decoder_plans(folders, maximum):
    # Trial groups can hard-link one immutable payload into every plan.
    # A new pass after timing must read it again, even on an unchanged inode.
    weights = {}

    def weight_hash(path):
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("expected regular decoder weights")
            key = before.st_dev, before.st_ino
            stamp = before.st_size, before.st_mtime_ns, before.st_ctime_ns
            if key not in weights:
                weights[key] = stamp, hashlib.file_digest(stream, "sha256").hexdigest()
            saved, digest_value = weights[key]
            after = path.stat()
            if (saved != stamp or not os.path.samestat(before, after)
                    or stamp != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                raise ValueError("decoder weights changed during inspection")
            return digest_value

    artifacts = {k: decoder_identity(f, maximum, weight_hash=weight_hash) for k, f in folders.items()}
    # Vary either the plan or the stream, never both in one trial.
    fixed = all(item.get("direct_stream") == artifacts["original"].get("direct_stream")
                for item in artifacts.values())
    if not fixed and stream_variants(artifacts):
        return artifacts
    if len({item["graph_sha256"] for item in artifacts.values()}) != len(folders):
        raise ValueError("duplicate physical decoder plan")
    for name, folder in folders.items():
        if name != "original":
            inspect_pair([folders["original"], folder], maximum, direct=True, weight_hash=weight_hash)
    return artifacts


def prompt_length(row):
    if (not isinstance(row, dict) or set(row) != {"token_ids"}
            or not isinstance(row["token_ids"], list) or not row["token_ids"]
            or any(type(i) is not int or i < 0 for i in row["token_ids"])):
        raise ValueError("expected a token_ids prompt without generation overrides")
    return len(row["token_ids"])


def lengths(panels):
    sizes = {key: list(map(prompt_length, rows)) for key, rows in panels.items()}
    if sizes["screen"] != sizes["holdout"] or len(set(sizes["screen"])) < 2:
        raise ValueError("expected matching panels with varied prompt lengths")
    return sizes["screen"]


RESUME = {n: json.dumps(dict(sequence=0, end=True, data=dict(max_new_tokens=n-1)),
                        separators=(",", ":")).encode()+b"\n" for n in (16, 17)}


def exchange(proc, packet, length, generated=17):
    start = perf_counter_ns()
    proc.stdin.write(packet)
    proc.stdin.flush()
    reply, first = receive(proc)
    if length is None:
        if set(reply) != {"ok"}:
            raise ValueError("unexpected forward result")
        return digest(reply["ok"]), first-start, None
    proc.stdin.write(RESUME[generated])
    proc.stdin.flush()
    final, end = receive(proc)
    ids = final["ok"]["token_ids"]
    if (not isinstance(ids, list) or len(ids) != generated or any(type(i) is not int or i < 0 for i in ids)
            or reply != {"partial": {"position": length, "token_ids": ids[:1]}}):
        raise ValueError("unexpected first token, position or continuation")
    return digest(ids), first-start, end-first


WARM_NS = 150_000_000


def measure(host, folder, panel, repeats, monitor, prompts=None, scheduler=None, protocol=graph_bursts, *, profile=None, generated=17):
    bursts = scheduler is not None
    if prompts:
        panel = [dict(item, max_new_tokens=1, more_generation=True) for item in panel]
    packets = [protocol.wire(item) for item in panel] if bursts else [(json.dumps(dict(id=str(i), model="graph", task="forward", input=item),
                           allow_nan=False, separators=(",", ":"))+"\n").encode()
               for i, item in enumerate(panel)]
    stop = Event()
    samples = [[] for _ in panel]
    decode = [[] for _ in panel]
    outputs = [None]*len(panel)
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, MUXRT_CACHE=tmp)
        for key in ("MUXRT_MEASURE_WORKER_STEPS", "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE"):
            env.pop(key, None)
        command = [host, "stream", folder/"deploy.json", "--reuse"]
        if bursts:
            command = [host, "run", folder/"deploy.json"]
            env["MUXRT_POLICY"] = scheduler
        with channel(command, env=env, start_new_session=True) as proc:
            def watch():
                peak = 0
                while not stop.wait(.01):
                    peak = max(peak, monitor(proc.pid))
                return peak

            with ThreadPoolExecutor(max_workers=1) as pool:
                observed = pool.submit(watch)
                try:
                    # Exclude the first complete pass (including process startup)
                    # from the minimum resident warmup interval.
                    warmup = 0
                    ready = None
                    while len(samples[0]) < repeats:
                        for i, packet in enumerate(packets):
                            if bursts:
                                result, elapsed, tail = protocol.exchange(proc, packet, panel[i])
                            else:
                                result, elapsed, tail = exchange(proc, packet, prompts[i] if prompts else None, generated)
                            if outputs[i] is not None and result != outputs[i]:
                                raise ValueError("unstable forward output")
                            outputs[i] = result
                            if ready is not None:
                                samples[i].append(elapsed)
                                if prompts or bursts:
                                    decode[i].append(tail)
                        if ready is None:
                            warmup += 1
                            if warmup == 1:
                                begin = perf_counter_ns()
                            elif perf_counter_ns()-begin >= WARM_NS:
                                ready = perf_counter_ns()-begin
                                warm = monitor(proc.pid)
                    if profile:
                        runtime = placement_state(proc.pid, profile["cpu_placement"], profile["turns"])
                    final = monitor(proc.pid)
                finally:
                    stop.set()
                peak = max(observed.result(), warm, final)
        if bursts:
            widths = [protocol.bindings(command, env, case, expected)
                      for case, expected in zip(panel, outputs, strict=True)]
    if min(warm, final) <= 0:
        raise RuntimeError("no GPU worker observed")
    row = dict(peak_bytes=peak, warmup_rounds=warmup, warmup_ns=ready, outputs=outputs)
    if profile:
        row["runtime"] = runtime
    if bursts:
        return dict(row, latency_ns=samples, completion_ns=decode, bindings=widths)
    if prompts:
        return dict(row, first_ns=samples, **{f"next{generated-1}_ns": decode})
    return dict(row, latency_ns=samples)


def prediction_scores(reply, length, expected, generated=17):
    """Keep only sample positions, excluding any intermediate prompt blocks."""
    ids = reply["ok"]["token_ids"]
    if len(ids) != generated or digest(ids) != expected:
        raise ValueError("score replay differs from timed generation")
    rows = [op for step in reply["trace"] for op in step["resources"]["operators"]
            if "top_scores" in op and op["position"] >= length-1]
    if [row["position"] for row in rows] != list(range(length-1, length-1+generated)):
        raise ValueError("incomplete prediction positions")
    scores = [row["top_scores"] for row in rows]
    if any(not ranked or ranked[0][0] != token for ranked, token in zip(scores, ids, strict=True)):
        raise ValueError("score replay does not reproduce greedy tokens")
    return scores


def check_cases(cases, timed):
    rows = check_panel.identities(cases, digest)
    if set(timed).intersection(row["prompt"] if isinstance(row, dict) else row for row in rows):
        raise ValueError("expected independent check prompts")
    return rows


def check_outputs(proc, cases):
    results = []
    for i, case in enumerate(cases):
        steps = check_panel.steps(case)
        prompt = case["token_ids"]
        data = dict(token_ids=prompt, max_new_tokens=1)
        if steps > 1:
            data["more_generation"] = True
        request = dict(id=str(i), model="graph", task="forward", input=data)
        proc.stdin.write((json.dumps(request)+"\n").encode())
        proc.stdin.flush()
        opening, _ = receive(proc)
        reply = opening
        if steps > 1:
            resume = dict(sequence=0, end=True, data=dict(max_new_tokens=steps-1))
            proc.stdin.write((json.dumps(resume)+"\n").encode())
            proc.stdin.flush()
            reply, _ = receive(proc)
        ids = reply["ok"]["token_ids"]
        if (not isinstance(ids, list) or len(ids) != steps
                or any(type(t) is not int or t < 0 for t in ids)
                or steps > 1 and opening != {"partial": {"position": len(prompt), "token_ids": ids[:1]}}):
            raise ValueError("invalid independent check output")
        results.append(ids)
    return results


def score_replay(host, folder, panels, outputs, checks, generated=17):
    # A separate, untimed stream keeps diagnostic downloads out of both
    # latency samples and the measured resident memory high-water mark.
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, MUXRT_CACHE=tmp, MUXRT_MEASURE_WORKER_STEPS="bindings")
        for key in ("EDGE_MEASURE_WORKER_STEPS", "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE"):
            env.pop(key, None)
        traces = {}
        with channel([host, "stream", folder/"deploy.json", "--reuse"], env=env) as proc:
            for panel, cases in panels.items():
                traces[panel] = []
                for i, case in enumerate(cases):
                    request = dict(id=str(i), model="graph", task="forward", trace=True,
                                   input=dict(case, max_new_tokens=generated, trace_top_scores=True))
                    proc.stdin.write((json.dumps(request)+"\n").encode())
                    proc.stdin.flush()
                    reply, _ = receive(proc)
                    traces[panel].append(prediction_scores(reply, len(case["token_ids"]), outputs[panel][i], generated))
            return traces, check_outputs(proc, checks)


def compare(host, folders, panels, repeats, *, decoder=False, scheduler=None, matrix=False, top_scores=False, check_prompts=None,
            generated=17):
    if type(generated) is not int or generated not in RESUME or (not decoder and generated != 17):
        raise ValueError("expected decoder generation length 16 or 17")
    if (matrix and not scheduler) or (decoder and scheduler) or (top_scores and not decoder):
        raise ValueError("choose one graph comparison mode")
    protocol = graph_bursts
    if matrix:
        from . import matrix_bursts as protocol
    bursts = scheduler is not None
    if len(folders) < 2 or repeats < 7:
        raise ValueError("expected alternatives and at least seven samples")
    hashes = {key: [digest(item) for item in rows] for key, rows in panels.items()}
    ids = [key for group in hashes.values() for key in group]
    if min(map(len, hashes.values())) < 3 or len(set(ids)) != len(ids):
        raise ValueError("expected distinct screening and holdout inputs")
    checks = []
    if check_prompts is not None:
        if not decoder:
            raise ValueError("prompt checks require a decoder comparison")
        checks = check_cases(check_prompts, ids)
        capacity = graph(folders["original"])["nodes"][0]["shape"][0]
        if any(len(case["token_ids"]) + check_panel.steps(case) > capacity for case in check_prompts):
            raise ValueError("check prompt exceeds graph capacity")
        top_scores = True
    device = CudaDevice(host)
    prompts = lengths(panels) if decoder else None
    profiles = (protocol.validate(panels, graph(folders["original"])) if matrix else
                protocol.validate(panels) if bursts else None)

    def identities():
        if bursts:
            return protocol.inspect(folders, profiles, scheduler)
        return decoder_plans(folders, max(prompts)) if decoder else inspect(folders)
    artifacts = identities()
    report = dict(schema="static-replay-v1", hardware=device.hardware, device_sha256=hashlib.sha256(device.queue.encode()).hexdigest(),
                  host_sha256=sha(host), artifacts=artifacts, cases=hashes, repeats=repeats, runs=[])
    if bursts:
        report.update(schema="matrix-replay-v1" if matrix else "burst-replay-v1",
                      profiles=profiles, scheduler=scheduler)
    if decoder:
        report.update(schema="decoder-replay-v1", prompt_lengths=prompts, generated=generated)
    with device.monitor() as monitor:
        for key in ("screen", "holdout"):
            panel = panels[key]
            for order in (list(folders), list(reversed(folders))):
                for name in order:
                    row = measure(host, folders[name], panel, repeats, monitor, prompts, scheduler, protocol,
                                  profile=artifacts[name].get("direct_stream"), generated=generated)
                    report["runs"].append(dict(panel=key, name=name, **row))
    if top_scores:
        report.update(schema="decoder-replay-v2", vocabulary=graph(folders["original"])["nodes"][-1]["shape"][1],
                      top_scores={})
        if checks:
            report.update(schema=check_panel.schema(checks), check_cases=checks)
            sequences = report["schema"] == "decoder-replay-v4"
            report["check_tokens" if sequences else "first_tokens"] = {}
        for name, folder in folders.items():
            outputs = {row["panel"]: row["outputs"] for row in report["runs"] if row["name"] == name}
            scores, tokens = score_replay(host, folder, panels, outputs, check_prompts or [], generated)
            report["top_scores"][name] = scores
            if checks:
                if sequences:
                    report["check_tokens"][name] = tokens
                else:
                    report["first_tokens"][name] = [ids[0] for ids in tokens]
    current = CudaDevice(host)
    if (identities() != artifacts or current.queue != device.queue
            or sha(host) != report["host_sha256"] or current.hardware != device.hardware):
        raise ValueError("deployment or hardware changed during comparison")
    return report


def main(argv=None, *, host=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     prog="axonmill-graph --muxrt HOST --measure" if host else None)
    if host is None:
        parser.add_argument("--host", type=Path, required=True)
    for opt in ("base", "screen", "holdout"):
        parser.add_argument("--"+opt, type=Path, required=True)
    parser.add_argument("--candidate", nargs=2, action="append", required=True, metavar=("NAME", "PATH"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bursts", choices=("interactive", "round-robin", "interactive-resident", "interactive-measured"),
                      help="measure grouped requests with the specified host scheduler")
    mode.add_argument("--matrix-bursts", choices=("interactive", "round-robin", "interactive-resident", "interactive-measured"))
    mode.add_argument("--decoder", action="store_true", help="measure first token and continuation separately")
    parser.add_argument("--generated", type=int, choices=(16, 17), default=17,
                        help="total decoder tokens including the first (16 for release comparisons)")
    parser.add_argument("--check-prompts", type=Path, help="untimed prediction checks on independent prompts")
    parser.add_argument("--top-scores", action="store_true", help="also replay decoder predictions with ranked scores")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args(argv)
    folders = {"original": args.base}
    for name, folder in args.candidate:
        if not name.strip() or name in folders:
            parser.error("expected unique candidate names")
        folders[name] = Path(folder)
    panels = {key: json.loads(getattr(args, key).read_bytes()) for key in ("screen", "holdout")}
    checks = json.loads(args.check_prompts.read_bytes()) if args.check_prompts else None
    if args.check_prompts and checks is None:
        parser.error("expected a check panel")
    print(json.dumps(compare(host or args.host, folders, panels, args.repeats,
                             decoder=args.decoder, scheduler=args.bursts or args.matrix_bursts,
                             matrix=bool(args.matrix_bursts), top_scores=args.top_scores,
                             check_prompts=checks, generated=args.generated),
                     indent=2))
