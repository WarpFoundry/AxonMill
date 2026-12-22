#!/usr/bin/env -S python3 -I -S -B
"""Install and exercise a decoder runtime inside a caller-owned private stage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(root, folder, expected):
    names = ("bin/muxrt", "bin/muxrt-cuda-probe", "LICENSE", "THIRD-PARTY-NOTICES.txt")
    receipt = folder / "runtime.json"
    for target in (folder / "bin", folder / "LICENSE", folder / names[-1], receipt):
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)

    (folder / "bin").mkdir()
    for name in names:
        shutil.copy(root / name, folder / name)
    files = {name: digest(folder / name) for name in names}
    if files["bin/muxrt"] != expected:
        raise ValueError("runtime changed after import")
    for metadata in ("policy.json", "sources.json"):
        if (folder / metadata).is_file():
            for name in (metadata, "text.json", "deploy.json"):
                files[name] = digest(folder / name)
            break

    graph = json.loads((folder / "package/muxrt_model.json").read_bytes())
    capacity = graph["targets"]["cuda"]["worker_options"]["graph"]["nodes"][0]["shape"][0]
    with TemporaryDirectory(dir=folder.parent) as cache:
        env = dict(os.environ, MUXRT_CACHE=cache, PATH=str(folder / "bin"))

        def generate(*options):
            command = [folder / "bin/muxrt", "generate", *options, folder,
                       "Hello", "4" if capacity >= 16 else "1"]
            return subprocess.check_output(command, env=env, timeout=120)

        if generate("--stream") != generate():
            raise ValueError("streamed text differs from whole completion")
    with receipt.open("x") as output:
        print(json.dumps(dict(schema="decoder-runtime-v1", files=files), indent=2), file=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("host_sha256")
    args = parser.parse_args()
    stage(Path(__file__).resolve().parents[2], args.folder.resolve(strict=True), args.host_sha256)
