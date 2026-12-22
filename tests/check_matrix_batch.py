"""Cross-request CUDA replay with a per-request native region and shared projection."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from .check_dynamic_rows import Projection
from axonmill.compilers.prefix import graph_command
from axonmill.compilers.native_regions import build
from fixtures.native_candidates import square
from axonmill.compilers.strategies import bind_scheduler


def check(host, library, root):
    model = Projection()
    model.weight = torch.nn.Parameter(torch.eye(16, dtype=torch.bfloat16))
    x = torch.zeros((4, 16), dtype=torch.bfloat16)
    dynamic = ({0: torch.export.Dim("rows", min=1, max=12)},)
    source = root/"input.pt2"
    torch.export.save(torch.export.export(model, (x,), dynamic_shapes=dynamic), source)
    lengths = [1, 12, 5, 8]
    inputs = [((torch.arange(n*16).reshape(n, 16)+i)%11-5).bfloat16() for i, n in enumerate(lengths)]
    cases = [dict(values=x.flatten().tolist()) for x in inputs]
    base, target = root/"base", root/"native"
    subprocess.run([*graph_command(host), source, base, "--row-range", "1", "12",
                    "--batch-size", "4"], check=True, timeout=120)
    bind_scheduler(base, "round-robin")
    build(host, base, target, library, None, cases, providers=[square])
    if (target/"deploy.json").read_bytes() != (base/"deploy.json").read_bytes():
        raise ValueError("native replacement lost deployment settings")
    packet = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", trace=True, input=case))+"\n"
                     for i, case in enumerate(cases))
    expected = {str(i): dict(shape=list(x.shape), values=model(x).flatten().tolist()) for i, x in enumerate(inputs)}
    results = {}
    for folder in (base, target):
        data = subprocess.check_output([host, "run", folder/"deploy.json"], text=True, input=packet,
                                       env=dict(os.environ, MUXRT_MEASURE_WORKER_STEPS="bindings",
                                                MUXRT_POLICY="round-robin"), timeout=90)
        rows = list(map(json.loads, data.splitlines()))
        if len(rows) != len(inputs) or {r["id"]: r["ok"] for r in rows} != expected:
            raise ValueError("matrix response identity mismatch")
        groups = []
        for row in sorted(rows, key=lambda r: int(r["id"])):
            step, = row["trace"]
            ops = step["resources"]["operators"]
            projection = ops[-1]
            groups.append(dict(rows=projection["rows"], projection=projection.get("projection_requests", 1),
                               element=max(o.get("token_requests", 1) for o in ops)))
        if ([g["rows"] for g in groups] != lengths or [g["projection"] for g in groups] != [3, 1, 3, 3]
                or any(g["element"] != (4 if folder == base else 1) for g in groups)):
            raise ValueError(f"unexpected grouping: {groups}")
        results[folder.name] = groups
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp)), indent=2))
