"""Check native region publication with a trusted MuxRT ABI test library."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from axonmill.compilers.native_regions import build
from .check_operator_import import check


def exercise(host, library, root):
    regions = [dict(nodes=["n1", "n2"], inputs=["n0"], operation="demo.square"),
               dict(nodes=["n3", "n4"], inputs=["n2"], operation="demo.square")]
    examples = [dict(values=x) for x in (list(range(-4, 4)), list(range(8)), [-8, 2, -1, 0, 4, 3, 5, -6])]
    reports = {}
    for fmt in ("onnx", "pt2"):
        target = root/("native-"+fmt)
        reports[fmt] = build(host, root/fmt, target, library, regions, examples)
        graph = json.loads((target/"package/muxrt_model.json").read_bytes())
        nodes = graph["targets"]["cuda"]["worker_options"]["graph"]["nodes"]
        if [n["op"] for n in nodes] != ["input", "native", "native", "mul"]:
            raise ValueError("expected two native calls and a standard consumer")
    if reports["pt2"] != reports["onnx"]:
        raise ValueError("frontend reports differ")
    rejected = root/"rejected"
    for operation, reason in (("unknown", subprocess.CalledProcessError), ("demo.incorrect", ValueError)):
        bad = [dict(regions[0], operation=operation), regions[1]]
        try:
            build(host, root/"onnx", rejected, library, bad, examples)
        except reason as error:
            if isinstance(error, ValueError) and "output mismatch" not in str(error):
                raise
        else:
            raise AssertionError("invalid native implementation accepted")
        if rejected.exists():
            raise AssertionError("failed trial was published")
    return reports


if __name__ == "__main__":
    host, library = (Path(p).resolve(strict=True) for p in sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        check(host, Path(tmp))
        print(json.dumps(exercise(host, library, Path(tmp)), indent=2))
