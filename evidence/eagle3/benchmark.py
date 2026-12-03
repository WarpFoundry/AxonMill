"""Stage an optional Qwen3 EAGLE3 MuxRT profile and time its real Unix service."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from axonmill.measure import endpoints, exchange


def stage(package, target, draft, revision, capacity, width, pack, rms=None):
    package.mkdir()
    files = []
    for prefix, source in (("target", target), ("draft", draft)):
        (package / prefix).mkdir()
        for file in sorted(source.iterdir()):
            if file.suffix not in (".safetensors", ".json", ".txt"):
                continue
            os.link(file.resolve(), package / prefix / file.name)
            files.append(f"{prefix}/{file.name}")
    target_files = [f for f in files if f.startswith("target/")]
    shutil.copyfile(ROOT / "evidence/dflash/target.py", package / "target.py")
    (package / "release.json").write_text(json.dumps({"target_revision": revision, "group_projections": False}))
    modules = ["eagle3_head", "eagle3_decoder", "dense_verifier", "speculative_graph",
               "speculative_gdn", "draft_chain_graph"]
    if rms:
        modules.extend(["norm", "graph_norm"])
    if pack:
        modules.extend(["projections", "grouped", "mlp_contract"])
    for module in modules:
        file = module + ".py"
        shutil.copyfile(ROOT / "axonmill/runtime" / file, package / file)
        files.append(file)
    common = dict(requires=["cuda"], resident_mib={"$device": 11150, "cpu:0": 2048},
                  session_mib={"$device": 256}, work_mib={"$device": 512}, context=capacity)
    plain = dict(common, profile="ar", files=["target.py", "release.json", *target_files])
    options = dict(target_revision=revision, draft_tokens=width, capacity=capacity, pack_parallel=pack, rms=rms)
    candidate = dict(common, profile="eagle3", speculative_decoding=dict(entrypoint="eagle3_decoder:bind", options=options),
                     plugin_warmups={"speculative_decoding": {"input_ids": [17, 19], "max_new_tokens": 8}})
    manifest = dict(abi=1, model="eagle3-comparison", tasks=["spec-generate"], entrypoint="target:load",
                    files=["target.py", "release.json", *files], targets={"cuda": [plain, candidate]})
    (package / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(a):
    a.output.mkdir(parents=True)
    if not a.package.exists():
        stage(a.package, a.target, a.draft, a.target_revision, a.capacity, a.width, a.packed, a.rms)
    manifest = json.loads((a.package / "muxrt_model.json").read_text())
    profiles = {row["profile"]: row for row in manifest["targets"]["cuda"]}
    release = json.loads((a.package / "release.json").read_text())
    if release["target_revision"] != a.target_revision or profiles[a.profile]["context"] != a.capacity:
        raise ValueError("existing package has a different target or context; use a new package path")
    if a.profile == "eagle3":
        loaded = profiles[a.profile]["speculative_decoding"]["options"]
        expected = {"draft_tokens": a.width, "pack_parallel": a.packed, "rms": a.rms}
        if any(loaded.get(key) != value for key, value in expected.items()):
            raise ValueError("existing package has other EAGLE3 options; use a new package path")
    panel = [json.loads(line) for line in a.panel.read_text().splitlines()]
    with endpoints(a.muxrt, [a.package], a.python, a.cache, a.output, 1280,
                   native=True, profile=a.profile) as socket:
        def generate(row):
            ids, = row["input_ids"]
            req = dict(id=uuid.uuid4().hex, model="eagle3-comparison", task="spec-generate",
                       input=dict(input_ids=ids, max_new_tokens=a.tokens, stop_ids=[]))
            t = perf_counter()
            out = exchange(socket, req)["ok"]
            wall = perf_counter() - t
            if len(out["token_ids"]) != a.tokens:
                raise ValueError("fixed output budget mismatch")
            out["token_ids"] = [out["token_ids"]]
            return dict(**row, elapsed_s=wall, **out)
        for row in panel:
            generate(row)
        with (a.output / "trials.jsonl").open("x") as writer:
            for rep in range(a.repeats):
                for row in panel:
                    print(json.dumps(dict(**generate(row), repeat=rep)), file=writer, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "package", "output", "panel", "muxrt", "python", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--target-revision", required=True)
    parser.add_argument("--profile", choices=("ar", "eagle3"), required=True)
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--rms", choices=("affine", "fused"))
    run(parser.parse_args())
