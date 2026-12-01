"""Emit a relocatable MuxRT release. Large immutable inputs may share filesystem blocks."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from .source import digest, link

HERE = Path(__file__).parent


def package_hashes(package):
    manifest = package / "muxrt_model.json"
    files = json.loads(manifest.read_text())["files"]
    return {name: digest(package / name) for name in [manifest.name, *files]}


def emit(
    source,
    output,
    name,
    recipe,
    context=4096,
    max_batch=1,
    budgets=None,
    attention="eager",
):
    source, output = Path(source), Path(output)
    if (source / "muxrt_model.json").exists():
        raise ValueError("emit requires a prepared source tree, not an emitted package")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "package"
        shutil.copytree(source, root, copy_function=link,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        shutil.copyfile(HERE / "runtime/model.py", root / "model.py")
        (root / "runtime.json").write_text(
            json.dumps({"max_batch": max_batch, "attention": attention})
        )
        bindings = []
        for stage in recipe:
            from .plugins import resolve

            bindings.extend(resolve(stage["plugin"])(root, stage))
        if any(b["module"] in {"projections", "gate_up_region", "swiglu"} or b.get("fuse_gate_up") for b in bindings):
            shutil.copyfile(HERE / "runtime/mlp_contract.py", root / "mlp_contract.py")
        (root / "recipe.json").write_text(
            json.dumps({"stages": recipe, "bindings": bindings}, indent=2)
        )
        # Stage plugins can import the architecture before a later transform
        # rewrites it. Seal source and binaries only; the worker compiles Python.
        for cache in root.rglob("__pycache__"):
            if cache.is_dir():
                shutil.rmtree(cache)
        files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
        manifest = dict(
            abi=1,
            model=name,
            entrypoint="model:build",
            files=files,
            tasks=["chat", "rsi-score", "rsi-generate"],
            targets={
                "cuda": dict(
                    context=context,
                    max_sessions=1,
                    requires=["cuda"],
                    resident_mib={"$device": 3072, "cpu:0": 4096},
                    work_mib={"$device": 1792},
                    session_mib={"$device": 256},
                    worker_timeout_ms=180000,
                )
            },
        )
        if budgets:
            manifest["targets"]["cuda"].update(
                {k: budgets[k] for k in ("resident_mib", "work_mib", "session_mib")}
            )
        (root / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(output)
