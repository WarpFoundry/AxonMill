"""Stage a native MuxRT text runtime in a private deployment directory."""
import json
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .artifacts import sha


def bundle(host, folder, expected_host):
    """Copy only installed runtime files, then exercise the staged text entry point."""
    (folder/"bin").mkdir()
    files = {}
    root = host.resolve().parent.parent
    for name in ("bin/muxrt", "bin/muxrt-cuda-probe", "LICENSE", "THIRD-PARTY-NOTICES.txt"):
        source = host if name == "bin/muxrt" else root/name
        target = folder/name
        shutil.copy(source, target)
        files[name] = sha(target)
    if files["bin/muxrt"] != expected_host:
        raise ValueError("runtime changed after import")
    if (folder/"policy.json").is_file():
        for name in ("policy.json", "text.json", "deploy.json"):
            files[name] = sha(folder/name)
    with TemporaryDirectory(dir=folder.parent) as cache:
        env = dict(os.environ, MUXRT_CACHE=cache, PATH=str((folder/"bin").resolve()))

        def generate(*args):
            return subprocess.run([folder/"bin/muxrt", "generate", *args], env=env,
                                  stdout=subprocess.PIPE, check=True, timeout=120).stdout

        # Older native hosts only support whole completions.
        if b"--stream" in generate("--help"):
            graph = json.loads((folder/"package/muxrt_model.json").read_bytes())
            capacity = graph["targets"]["cuda"]["worker_options"]["graph"]["nodes"][0]["shape"][0]
            args = (folder, "Hello", "4" if capacity >= 16 else "1")
            if generate("--stream", *args) != generate(*args):
                raise ValueError("streamed text differs from whole completion")
        else:
            generate(folder, "Hello", "1")
    (folder/"runtime.json").write_text(json.dumps(dict(schema="decoder-runtime-v1", files=files),
                                                  indent=2)+"\n")
