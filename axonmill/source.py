"""Acquire a versioned model implementation and pair it with local safetensors."""

import errno
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote


def fetch(url):
    return subprocess.check_output(
        [
            "curl",
            "-q",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "90",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--",
            url,
        ]
    )


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link(source, dest):
    source = Path(source).resolve(strict=True)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
            raise
        with Path(source).open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def acquire(weights, hub, revision, dest):
    from transformers.models.auto.configuration_auto import model_type_to_module_name

    weights = Path(weights).absolute()
    folder = weights if weights.is_dir() else weights.parent
    checkpoint = dest / "checkpoint"
    checkpoint.mkdir(parents=True)
    hub_path = "/".join(quote(s, safe="") for s in hub.split("/"))
    info = json.loads(
        fetch(
            f"https://huggingface.co/api/models/{hub_path}/revision/{quote(revision, safe='')}"
        )
    )
    pinned = info["sha"]
    files = {item["rfilename"] for item in info["siblings"]}
    cfg_bytes = fetch(f"https://huggingface.co/{hub_path}/resolve/{pinned}/config.json")
    upstream = json.loads(cfg_bytes)
    cfg = (
        json.loads((folder / "config.json").read_bytes())
        if (folder / "config.json").exists()
        else upstream
    )
    if cfg["model_type"] != upstream["model_type"]:
        raise ValueError("local config disagrees with the architecture repository")
    (checkpoint / "config.json").write_text(json.dumps(cfg, indent=2))
    index = folder / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if weights.is_file() and weights.name not in names:
            raise ValueError("input file is outside the checkpoint index")
        link(index, checkpoint / index.name)
    else:
        shards = (
            [weights] if weights.is_file() else sorted(folder.glob("*.safetensors"))
        )
        if len(shards) != 1:
            raise ValueError(
                "multiple safetensors shards require model.safetensors.index.json"
            )
        names = [shards[0].name]
    hashes = {}
    for name in names:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid checkpoint shard {name}")
        target = name if index.exists() else "model.safetensors"
        link(folder / name, checkpoint / target)
        hashes[target] = digest(checkpoint / target)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "special_tokens_map.json",
        "added_tokens.json",
        "merges.txt",
        "vocab.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        if (folder / name).is_file():
            link(folder / name, checkpoint / name)
        elif name in files:
            (checkpoint / name).write_bytes(
                fetch(f"https://huggingface.co/{hub_path}/resolve/{pinned}/{name}")
            )
    version = importlib.metadata.version("transformers")
    module = model_type_to_module_name(cfg["model_type"])
    architecture = cfg["architectures"][0]
    mapping = cfg.get("auto_map", {})
    custom = next(
        (
            kind
            for kind in ("AutoModelForImageTextToText", "AutoModelForCausalLM")
            if kind in mapping
        ),
        None,
    )
    if custom:
        reference = mapping[custom]
        if "--" in reference:
            raise ValueError(
                "cross-repository architecture code needs an explicitly pinned source plugin"
            )
        module_name, _, class_name = reference.rpartition(".")
        entry = module_name.replace(".", "/") + ".py"
        if entry not in files or not class_name:
            raise ValueError("missing Hub architecture entry file")
        for name in sorted(f for f in files if f.endswith(".py")):
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("invalid Hub source path")
            path = checkpoint / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(
                fetch(
                    f"https://huggingface.co/{hub_path}/resolve/{pinned}/{quote(name)}"
                )
            )
        url = f"https://huggingface.co/{hub_path}/resolve/{pinned}/{entry}"
        path = checkpoint / entry
    else:
        git_ref = json.loads(
            fetch(
                f"https://api.github.com/repos/huggingface/transformers/commits/v{version}"
            )
        )["sha"]
        url = f"https://raw.githubusercontent.com/huggingface/transformers/{git_ref}/src/transformers/models/{module}/modeling_{module}.py"
        path = dest / "architecture.py"
        path.write_bytes(fetch(url))
        license_url = f"https://raw.githubusercontent.com/huggingface/transformers/{git_ref}/LICENSE"
        (dest / "ARCHITECTURE-LICENSE").write_bytes(fetch(license_url))
    if (folder / "LICENSE").is_file():
        link(folder / "LICENSE", dest / "WEIGHTS-LICENSE")
    receipt = dict(
        hub=hub,
        hub_revision=pinned,
        requested_revision=revision,
        architecture_path=str(path.relative_to(dest)),
        weights_sha256=hashes,
        architecture=architecture,
        module=f"transformers.models.{module}.modeling_{module}",
        transformers=version,
        source_url=url,
        source_sha256=digest(path),
        custom_loader=custom,
    )
    (dest / "source.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
