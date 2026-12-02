"""Export a transfer package for MuxRT's verified artifact installer."""

import argparse
import json
import os
from pathlib import Path

from axonmill.family_transfer import checkpoint_plan
from axonmill.source import digest, link

REPO = Path(__file__).resolve().parents[3]
MODULES = (
    "family_transfer",
    "fixed_gdn_graph",
    "gdn_decode_kernels",
    "gdn_prefill",
    "int8_decode",
    "mxfp8",
    "norm",
    "adaptive_fp4_input",
    "folded_gate",
    "fp8",
    "prefill_rotary",
    "svd_gate",
    "hardware_fp4_pack",
    "blockscaled_matmul",
)


def export(work, native, role, dest, stage_links, peak):
    base = work / "packages/base"
    checkpoint_plan(base / "checkpoint")
    if peak <= 4096:
        raise ValueError("peak budget must cover the fixed workspace and session grant")
    dest.mkdir(parents=True, exist_ok=False)

    def asset(source, name):
        out = dest / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if stage_links:
            os.symlink(source.resolve(strict=True), out)
        else:
            link(source, out)

    manifest = json.loads((base / "muxrt_model.json").read_text())
    for name in manifest["files"]:
        if name not in ("recipe.json", "model.py", "runtime.json"):
            asset(base / name, name)
    asset(REPO / "axonmill/runtime/model.py", "model.py")
    runtime = json.loads((base / "runtime.json").read_text())
    runtime["score_suffix_logits"] = True
    if role != "base":
        runtime["stage_weights_on_cpu"] = True
    (dest / "runtime.json").write_text(json.dumps(runtime))
    bindings = []
    if role != "base":
        factors = Path((work / "factor-directory").read_text())
        fitted = json.loads((factors / "manifest.json").read_text())
        if fitted["identity"]["inputs"] != digest(work / "inputs-identity.json"):
            raise ValueError("calibration inputs differ from this transfer experiment")
        inputs = json.loads((work / "inputs-identity.json").read_text())
        weights = {
            p.name: digest(p) for p in (base / "checkpoint").glob("*.safetensors")
        }
        if (
            weights != inputs["weights"]
            or digest(work / "inputs.json") != inputs["inputs"]
        ):
            raise ValueError(
                "weights or rendered inputs disagree with the calibration receipt"
            )
        for name, checksum in fitted["files"].items():
            if digest(factors / name) != checksum:
                raise ValueError(f"invalid fitted artifact {name}")
            asset(factors / name, "factors/" + name)
        asset(work / f"alignment-{role}.safetensors", "alignment.safetensors")
        for name in ("libint8_decode.so", "libmxfp8_matmul.so"):
            asset(native / name, name)
        asset(
            REPO / "profiles/rotary-folded-transfer.json",
            "profiles/rotary-folded-transfer.json",
        )
        for name in [
            "__init__.py",
            "family_transfer.py",
            "compilers/__init__.py",
            "compilers/folded_gate.py",
            "compilers/nvfp4_scales.py",
            "runtime/__init__.py",
            *(f"runtime/{m}.py" for m in MODULES),
        ]:
            asset(REPO / "axonmill" / name, "portable/" + name)
        asset(REPO / "axonmill/runtime/transfer_binding.py", "transfer_binding.py")
        bindings.append({"module": "transfer_binding", "role": role})
    (dest / "recipe.json").write_text(json.dumps({"bindings": bindings, "stages": []}))
    manifest["files"] = sorted(
        str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()
    )
    manifest["model"] = "transfer-" + ("bf16" if role == "base" else role)
    manifest["targets"]["cuda"].update(
        resident_mib={"$device": peak - 4096, "cpu:0": 4096},
        work_mib={"$device": 3072},
        session_mib={"$device": 1024},
    )
    (dest / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("work", "native"):
        p.add_argument(k, type=Path)
    p.add_argument("role", choices=("base", "rotary", "folded"))
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--stage-links",
        action="store_true",
        help="Stage local paths for MuxRT to verify and materialize",
    )
    p.add_argument(
        "--peak",
        type=int,
        required=True,
        help="Measured device budget in MiB including session/workspace",
    )
    export(**vars(p.parse_args()))
