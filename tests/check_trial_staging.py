"""Compare individual imports and group staging on a trusted decoder export."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

from axonmill.compilers.prefix import graph_command
from axonmill.compilers import prefix
from axonmill.compilers.artifacts import sha


def check(host, source, root):
    base = root/"base"
    command = graph_command(host)

    def run(*args):
        subprocess.run([*command, *args], check=True, timeout=300, stdout=subprocess.DEVNULL)

    run(source, base)
    seed = prefix.compile_plan(base, greedy=True)
    plans = [dict(seed, prefill_rows=n) for n in (32, 16, 8, 4)]
    weight = Path("package/weights.bin")
    metadata = ("deploy.json", "mapping.json", "package/worker", "package/muxrt_model.json")
    path = root/"plans.json"
    results = {}
    reference = []
    for grouped in (False, True):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp)/"trials"
            start = perf_counter()
            if grouped:
                path.write_text(json.dumps(plans))
                run(base, dest, "--plan", path, "--stage-plans")
            else:
                for i, plan in enumerate(plans):
                    path.write_text(json.dumps(plan))
                    run(base, dest/str(i), "--plan", path)
            seconds = perf_counter()-start
            files = {}
            for i, plan in enumerate(plans):
                folder = dest/str(i)
                prefix.verify_import(folder, plan, 1)
                hashes = {k: sha(folder/k) for k in metadata}
                if not grouped:
                    reference.append(hashes)
                elif hashes != reference[i]:
                    raise ValueError("group changed deployment files")
                if (folder/weight).samefile(base/weight):
                    raise ValueError("group aliases caller inputs")
                st = (folder/weight).stat()
                files[st.st_dev, st.st_ino] = st.st_size
            results["group" if grouped else "individual"] = dict(
                seconds=seconds, weight_files=len(files), unique_weight_bytes=sum(files.values()))
    return dict(graph=seed["graph_sha256"], weights=seed["weights_sha256"], host=sha(host),
                manifests=[r["package/muxrt_model.json"] for r in reference], **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(args.host, args.source, Path(tmp)), indent=2))
