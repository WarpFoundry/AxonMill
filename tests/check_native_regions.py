"""Check native region publication with a trusted MuxRT ABI test library."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from axonmill.compilers.native_regions import build
from axonmill.compilers.regions import Pattern
from .check_operator_import import check


square = Pattern("demo.square", ("x",), (
    ("product", "mul", ("x", "x"), {}),
    ("output", "relu", ("product",), {}),
))


def exercise(host, library, root):
    examples = [dict(values=x) for x in (list(range(-4, 4)), list(range(8)), [-8, 2, -1, 0, 4, 3, 5, -6])]
    samples = root/"examples.json"
    samples.write_text(json.dumps(examples))
    reports = {}
    for fmt in ("onnx", "pt2"):
        target = root/("native-"+fmt)
        command = [sys.executable, "-B", "-m", "axonmill.compilers.native_regions",
                   "--muxrt", host, "--base", root/fmt, "--output", target, "--library", library,
                   "--provider", "tests.check_native_regions:square", "--examples", samples]
        reports[fmt] = json.loads(subprocess.check_output(command))
        regions = reports[fmt]["plan"]["regions"]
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
