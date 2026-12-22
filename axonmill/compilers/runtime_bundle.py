"""Stage a native MuxRT text runtime in a private deployment directory."""
import json
import subprocess

from .artifacts import sha


def bundle(host, folder, expected_host):
    """Delegate staging to the installed builder and verify its returned host."""
    helper = host.resolve().parent.parent/"libexec/axonmill/stage-runtime-v1"
    if not helper.is_file():
        raise FileNotFoundError(f"bundling requires an AxonMill installation with stage-runtime-v1: {helper}")
    if sha(host) != expected_host:
        raise ValueError("runtime changed after import")
    subprocess.run([helper, folder, expected_host], check=True, timeout=300)
    receipt = json.loads((folder/"runtime.json").read_bytes())
    if (receipt["schema"] != "decoder-runtime-v1"
            or receipt["files"]["bin/muxrt"] != expected_host
            or sha(folder/"bin/muxrt") != expected_host):
        raise ValueError("staged runtime does not match import")
