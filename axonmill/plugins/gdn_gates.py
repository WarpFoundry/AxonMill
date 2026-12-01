"""Lower adjacent DeltaNet gate equations in the pinned architecture source."""

import ast
import shutil
from pathlib import Path


def apply(root, stage):
    source = root / "architecture.py"
    if not source.is_file():
        raise ValueError("DeltaNet gate fusion requires a packaged architecture module")
    tree = ast.parse(source.read_text())
    pattern = ast.parse(
        "beta = b.sigmoid()\ng = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)"
    ).body
    expected = [ast.dump(node) for node in pattern]
    classes = []
    for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
        for method in cls.body:
            if (
                not isinstance(method, ast.FunctionDef)
                or method.name != "forward"
                or method.decorator_list
            ):
                continue
            nodes = [ast.dump(node) for node in method.body]
            sites = [i for i in range(len(nodes) - 1) if nodes[i : i + 2] == expected]
            if len(sites) != 1:
                continue
            start = sites[0]
            method.body[start : start + 2] = ast.parse(
                "beta, g = _axonmill_gates(a, b, self._axonmill_decay, self._axonmill_bias)"
            ).body
            filename = f"gates_{cls.name}.py"
            (root / filename).write_text(
                "from __future__ import annotations\n" + ast.unparse(method) + "\n"
            )
            classes.append(cls.name)
    if not classes:
        raise ValueError("no matching DeltaNet gate equations in the supplied model")
    shutil.copyfile(
        Path(__file__).parents[1] / "runtime/gdn_gates.py", root / "gdn_gates.py"
    )
    return [dict(module="gdn_gates", classes=classes)]
