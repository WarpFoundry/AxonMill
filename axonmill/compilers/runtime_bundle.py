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
        subprocess.run([folder/"bin/muxrt", "generate", folder, "Hello", "1"],
                       env=dict(os.environ, MUXRT_CACHE=cache, PATH=str((folder/"bin").resolve())),
                       stdout=subprocess.DEVNULL, check=True, timeout=120)
    (folder/"runtime.json").write_text(json.dumps(dict(schema="decoder-runtime-v1", files=files),
                                                  indent=2)+"\n")
