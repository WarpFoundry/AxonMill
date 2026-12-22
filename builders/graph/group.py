"""Combine two immutable, single-stream decoder deployments under one fixed grant."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from .batch import inspect_decoder, sha
from .ir import _digest, _file_chunks, _stage_weights, prefill_weight_bytes, resident_device_mib


def _member(source, task, folder, index):
    width, info, manifest = inspect_decoder(source, 1, direct=True)
    target = manifest["targets"]["cuda"]
    options = target["worker_options"]
    if (set(manifest) != {"abi", "files", "model", "targets", "tasks"}
            or set(manifest["targets"]) != {"cuda"}
            or set(target) != {"native_worker", "max_sessions", "resident_mib", "session_mib",
                               "work_mib", "execution_plan", "state_spec", "worker_options"}
            or width != 1 or set(options) != {"graph"} or manifest["tasks"] != ["forward"]
            or manifest["model"] != "graph" or manifest["abi"] != 1):
        raise ValueError("expected a single-stream graph decoder without routing")
    graph = options["graph"]
    mapping = json.loads((source/"mapping.json").read_bytes())
    if mapping["graph_sha256"] != _digest(graph):
        raise ValueError("graph digest mismatch")
    path = folder/"weights.bin"
    size, digest = _stage_weights(_file_chunks(source/"package/weights.bin"), path)
    extra = prefill_weight_bytes(graph)
    if (target["resident_mib"] != {"$device": resident_device_mib(size + extra), "cpu:0": 256}
            or target["work_mib"] != {"$device": 16} or set(target["session_mib"]) != {"$device"}):
        raise ValueError("unexpected decoder reservation")
    if digest != mapping["weights_sha256"] or digest != info["weights_sha256"]:
        raise ValueError("weight digest mismatch")

    def inspect(sessions):
        # Only the installed builder's binary inspects the staged weight bytes.
        probe = subprocess.run([folder/"worker", "--inspect-graph", folder],
                               input=json.dumps(dict(options=options, max_sessions=sessions)),
                               capture_output=True, text=True, timeout=120)
        if probe.returncode:
            raise ValueError(f"invalid decoder {task}: {probe.stderr.strip()}")
        actual = json.loads(probe.stdout)
        if (actual["version"] != 1 or actual["execution_plan"] != target["execution_plan"]
                or actual.get("prefill_weight_bytes", 0) != extra
                or actual["state_spec"] != target["state_spec"]
                or ("workspace_bytes" in mapping and actual["workspace_bytes"] != mapping["workspace_bytes"])
                or (actual["workspace_bytes"]+1048575)//1048576 != info["session_mib"]):
            raise ValueError("resident plan or workspace mismatch")
        return actual

    prefix = graph["prefix"]
    private = {flag for flag in ("decode_graph", "reserved_session") if flag in prefix}
    if "reserved_session" in private and (prefix["reserved_session"] is not True
            or prefix.get("decode_graph") is not True or prefix.get("contiguous_history") is not True):
        raise ValueError("invalid reserved session")
    if private:
        if prefix["decode_graph"] is not True:
            raise ValueError("invalid decode replay flag")
        # Only the new group owns the two-slot allocation. Neither a captured
        # workspace nor a single lease can be reused across those slots.
        original = inspect(1)
        for flag in private:
            if original.get(flag) is not True:
                raise ValueError(f"worker did not confirm {flag}")
            del prefix[flag]
            info["source_" + flag] = True
    actual = inspect(2)
    if private and (original["workspace_bytes"] != actual["workspace_bytes"]
                    or any(flag in actual for flag in private)):
        raise ValueError("private workspace survived group lowering or changed size")
    path.rename(folder/f"weights{index}.bin")
    member = dict(task=task, graph=graph, execution_plan=actual["execution_plan"], state_spec=actual["state_spec"])
    return member, dict(**info, manifest_sha256=sha(source/"package/muxrt_model.json")), size + extra


def group(sources, destination, tasks, worker):
    if (len(sources) != 2 or len(tasks) != 2 or len(set(tasks)) != 2
            or any(not re.fullmatch(r"[a-z][a-z0-9_-]{0,62}", key) for key in tasks)):
        raise ValueError("expected two distinct lowercase task names")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)/"deployment"
        folder = root/"package"
        folder.mkdir(parents=True)
        shutil.copy2(worker, folder/"worker")
        members, identities, size = [], {}, 0
        for i, (source, task) in enumerate(zip(sources, tasks, strict=True)):
            member, info, n = _member(source, task, folder, i)
            members.append(member)
            identities[task] = info
            size += n
        # Dispatch is serialized. Either task may occupy both live slots.
        target = dict(native_worker="worker", max_sessions=2,
                      resident_mib={"$device": resident_device_mib(size), "cpu:0": 512},
                      session_mib={"$device": max(m["session_mib"] for m in identities.values())},
                      work_mib={"$device": 16}, worker_options=dict(resident_graphs=members))
        manifest = dict(abi=1, model="graph-group", tasks=list(tasks), targets=dict(cuda=target),
                        files=["weights0.bin", "weights1.bin", "worker"])
        deployment = dict(models=[dict(path="package", device="gpu", prewarm=False)])
        for path, value in ((folder/"muxrt_model.json", manifest), (root/"deploy.json", deployment),
                            (root/"mapping.json", dict(members=identities))):
            path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n")
        root.rename(destination)


def main(worker):
    parser = argparse.ArgumentParser(prog="axonmill-graph --muxrt HOST --group", description=__doc__)
    parser.add_argument("sources", nargs=2, type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tasks", nargs=2, required=True)
    if worker is None:
        parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args(sys.argv[2:])
    try:
        group(args.sources, args.destination, args.tasks, worker or args.worker)
    except (IndexError, KeyError, TypeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
