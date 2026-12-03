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


def stage(package, target, draft, revision, capacity, width, pack, rms=None, fused_residual=False, native_ops=False, profile_rounds=False, int8_pack=None):
    if native_ops and not (pack and fused_residual):
        raise ValueError("native operations require packed projections and fused residuals")
    if int8_pack and not pack:
        raise ValueError("the INT8 proposal profile requires packed draft projections")
    package.mkdir()
    files = []
    for prefix, source in (("target", target), ("draft", draft)):
        (package / prefix).mkdir()
        for file in sorted(source.iterdir()):
            if file.suffix not in (".safetensors", ".json", ".txt", ".jinja", ".model"):
                continue
            os.link(file.resolve(), package / prefix / file.name)
            files.append(f"{prefix}/{file.name}")
    target_files = [f for f in files if f.startswith("target/")]
    shutil.copyfile(ROOT / "evidence/dflash/target.py", package / "target.py")
    shutil.copyfile(ROOT / "evidence/chat_request.py", package / "chat_request.py")
    (package / "release.json").write_text(json.dumps({"target_revision": revision, "group_projections": False}))
    modules = ["eagle3_head", "eagle3_decoder", "dense_verifier", "speculative_graph",
               "speculative_gdn", "draft_chain_graph"]
    if fused_residual:
        modules.append("eagle3_residual")
    draft_extra_mib = 0
    if int8_pack:
        modules.extend(["eagle3_int8", "int8_decode"])
        for file in ("libint8_decode.so", "eagle3-int8.safetensors"):
            shutil.copyfile(int8_pack / file, package / file)
            files.append(file)
        weight_bytes = (package / "eagle3-int8.safetensors").stat().st_size
        draft_extra_mib = (weight_bytes + (1 << 20) - 1) // (1 << 20)
        draft_extra_mib += 1  # Small activation and scale scratch for all six projections.
    if rms:
        modules.extend(["norm", "graph_norm"])
    if pack:
        modules.extend(["projections", "grouped", "mlp_contract"])
    for module in modules:
        file = module + ".py"
        shutil.copyfile(ROOT / "axonmill/runtime" / file, package / file)
        files.append(file)
    entrypoint = "eagle3_decoder:bind"
    if profile_rounds:
        shutil.copyfile(ROOT / "evidence/eagle3/phase_profile.py", package / "phase_profile.py")
        files.append("phase_profile.py")
        entrypoint = "phase_profile:bind"
    common = dict(requires=["cuda"], resident_mib={"$device": 11150, "cpu:0": 2048},
                  session_mib={"$device": 256}, work_mib={"$device": 512}, context=capacity)
    plain = dict(common, profile="ar", files=["target.py", "chat_request.py", "release.json", *target_files])
    options = dict(target_revision=revision, draft_tokens=width, capacity=capacity, pack_parallel=pack, rms=rms, fused_residual=fused_residual, native_ops=native_ops, draft_int8=bool(int8_pack))
    candidate = dict(common, profile="eagle3", speculative_decoding=dict(entrypoint=entrypoint, options=options),
                     plugin_warmups={"speculative_decoding": {"input_ids": [17, 19], "max_new_tokens": 8}})
    if int8_pack:
        candidate["resident_mib"] = {**common["resident_mib"], "$device": 11150 + draft_extra_mib}
    manifest = dict(abi=1, model="eagle3-comparison", tasks=["spec-generate", "chat"], entrypoint="target:load",
                    files=["target.py", "chat_request.py", "release.json", *files], targets={"cuda": [plain, candidate]})
    (package / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(a):
    a.output.mkdir(parents=True)
    if not a.package.exists():
        stage(a.package, a.target, a.draft, a.target_revision, a.capacity, a.width, a.packed, a.rms, a.fused_residual, a.native_ops, a.profile_rounds, a.int8_pack)
    manifest = json.loads((a.package / "muxrt_model.json").read_text())
    profiles = {row["profile"]: row for row in manifest["targets"]["cuda"]}
    release = json.loads((a.package / "release.json").read_text())
    if release["target_revision"] != a.target_revision or profiles[a.profile]["context"] != a.capacity:
        raise ValueError("existing package has a different target or context; use a new package path")
    if a.profile == "eagle3":
        plugin = profiles[a.profile]["speculative_decoding"]
        if (plugin["entrypoint"] == "phase_profile:bind") != a.profile_rounds:
            raise ValueError("existing package uses a different timing mode; use a new package path")
        loaded = plugin["options"]
        expected = {"draft_tokens": a.width, "pack_parallel": a.packed, "rms": a.rms}
        if (loaded.get("draft_int8", False) != bool(a.int8_pack) or loaded.get("fused_residual", False) != a.fused_residual or loaded.get("native_ops", False) != a.native_ops
                or any(loaded.get(key) != value for key, value in expected.items())):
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
        if a.smoke_chat:
            data = dict(messages=[dict(role="user", content="What is the capital of China?")],
                        max_tokens=32, chat_template_kwargs={"enable_thinking": False})
            output = exchange(socket, dict(id=uuid.uuid4().hex, model=manifest["model"],
                                           task="chat", input=data))["ok"]
            if not output["text"].strip() or (a.profile == "eagle3" and not output["verification_steps"]):
                raise ValueError("chat did not return text through the selected profile")
            (a.output / "chat.json").write_text(json.dumps(dict(input=data, output=output), indent=2) + "\n")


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
    parser.add_argument("--fused-residual", action="store_true")
    parser.add_argument("--native-ops", action="store_true")
    parser.add_argument("--profile-rounds", action="store_true", help="collect CPU/CUDA phase timings for serial requests")
    parser.add_argument("--int8-pack", type=Path, help="prepared draft-only W8A8 package")
    parser.add_argument("--smoke-chat", action="store_true", help="verify the ordinary chat endpoint after timing")
    run(parser.parse_args())
