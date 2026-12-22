"""Exercise decoder admission, cancellation and reuse at a fixed admission limit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from pathlib import Path
from threading import Barrier

from builders.graph.batch import sha, stream_binding
from .graph_group import call, owners, serving


def sdk_replay(host, sdk, deploy, requests, reference, count):
    """Drive a single Rust executor through the same boundaries used by the service."""
    catalog = json.loads(subprocess.check_output([host, "resolve", deploy], timeout=30))
    plan, = catalog["plans"]
    messages, expected = [], []
    for job in requests:
        job.pop("trace")
        ids = reference[job["id"]]
        messages.extend([job, dict(sequence=0, end=True, data=dict(max_new_tokens=count-1))])
        expected.extend([dict(partial=dict(position=len(job["input"]["token_ids"]), token_ids=ids[:1])),
                         dict(ok=dict(token_ids=ids))])
    payload = "".join(json.dumps(message)+"\n" for message in messages)
    replies = subprocess.check_output([sdk, deploy, plan["id"], "--reuse"], text=True,
                                      input=payload, timeout=120)
    if list(map(json.loads, replies.splitlines())) != expected:
        raise ValueError("direct SDK and shared service disagree")
    return dict(sdk_sha256=sha(sdk), matched_requests=len(requests))


def exercise(host, folder, sdk=None):
    manifest = folder/"package/muxrt_model.json"
    target = json.loads(manifest.read_bytes())["targets"]["cuda"]
    capacity = target["max_sessions"]
    width = target.get("step_batch", {}).get("forward", 1)
    if not 1 <= width <= min(8, capacity) or not 2 <= capacity <= 64:
        raise ValueError("expected at least two sessions and a valid batch width")
    count = 18
    lengths = (15, 16, 17, 31, 32, 33)
    prompts = {str(i): list(range(3+i, 3+i+lengths[i % len(lengths)])) for i in range(capacity+1)}

    def request(key, split):
        data = dict(token_ids=prompts[key], max_new_tokens=count)
        if split:
            data.update(max_new_tokens=1, more_generation=True)
        return dict(model="graph", task="forward", trace=split, id=key, input=data)

    deploy = folder/"deploy.json"
    config = json.loads(deploy.read_bytes())
    binding = stream_binding(config)
    if config != dict(models=[dict(device="gpu", path="package", prewarm=False)]):
        raise ValueError("expected local graph deployment")
    with serving(host, deploy) as (sock, _):
        reference = {k: call(sock, request(k, False))["ok"]["token_ids"] for k in prompts}
    if (any(len(ids) != count for ids in reference.values())
            or len(set(map(tuple, reference.values()))) < 2):
        raise ValueError("incomplete or indistinguishable controls")

    if sdk:
        binding.update(sdk_replay(host, sdk, deploy, [request(k, True) for k in prompts], reference, count))

    with serving(host, deploy) as (sock, _):
        def open_session(k):
            result = call(sock, request(k, True), timeout=30)
            expected = dict(position=len(prompts[k]), token_ids=reference[k][:1])
            if (result.get("id") != k or result.get("await_input") is not True
                    or result["next_sequence"] != 0 or result["partial"] != expected):
                raise ValueError("different first token or input boundary")

        active = list(prompts)[:-1]
        for key in active:
            open_session(key)
        before = owners(sock)
        if before != sorted(active):
            raise ValueError("missing resident session")
        removed = active.pop(1)
        if call(sock, {"cancel": removed}).get("cancel_requested") is not True:
            raise ValueError("cancellation rejected")
        replacement = str(capacity)
        open_session(replacement)
        active.append(replacement)
        after = owners(sock)
        if after != sorted(active):
            raise ValueError("unexpected owner after slot reuse")
        barrier = Barrier(capacity, timeout=30)

        def resume(k):
            barrier.wait()
            result = call(sock, dict(append_input=k, chunk=dict(sequence=0, end=True,
                                                               data=dict(max_new_tokens=count-1))))
            if result["id"] != k or result["ok"]["token_ids"] != reference[k]:
                raise ValueError("concurrent continuation differs from isolated control")
            widths = [step["batch_width"] for step in result["trace"] if step["phase"] == "decode"]
            if len(widths) != count-1 or not all(1 <= w <= width for w in widths):
                raise ValueError("invalid decode schedule")
            return widths

        with ThreadPoolExecutor(capacity) as pool:
            order = active[::-1]
            traces = dict(zip(order, pool.map(resume, order), strict=True))
        if max(map(max, traces.values())) != width:
            raise ValueError("configured step width was never exercised")
        remaining = owners(sock)
        if remaining:
            raise ValueError("session still owned after completion")
    return dict(**binding, deploy_sha256=sha(deploy), manifest_sha256=sha(manifest), mapping_sha256=sha(folder/"mapping.json"),
                worker_sha256=sha(manifest.parent/"worker"), weights_sha256=sha(manifest.parent/"weights.bin"),
                max_sessions=capacity, batch_size=width, session_mib=target["session_mib"]["$device"],
                before=before, cancelled=removed, after=after, remaining=remaining,
                decode_widths=traces, isolated_ids=reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "onnx", "pt2"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sdk", type=Path, help="also compare the stream_input Rust SDK example")
    args = parser.parse_args()
    results = {name: exercise(args.host, getattr(args, name), args.sdk) for name in ("onnx", "pt2")}
    if results["onnx"]["mapping_sha256"] == results["pt2"]["mapping_sha256"]:
        raise ValueError("expected distinct source mappings")
    for field in ("batch_size", "max_sessions", "isolated_ids", "deploy_sha256", "manifest_sha256", "worker_sha256", "weights_sha256"):
        if results["onnx"][field] != results["pt2"][field]:
            raise ValueError("different frontend results")
    print(json.dumps(dict(host_sha256=sha(args.host), imports=results), indent=2))


if __name__ == "__main__":
    main()
