"""Package decode graph replay for a verified gated DeltaNet forward contract."""

import ast
import hashlib
from pathlib import Path
import shutil

FORWARD_SHA256 = "444e97072140989833953061cff491e6b82c61e8c650957fbd2284b6f0a9235d"


def apply(root, stage):
    tree = ast.parse((root / "architecture.py").read_text())
    classes = [
        cls.name
        for cls in tree.body if isinstance(cls, ast.ClassDef)
        for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name == "forward"
        and hashlib.sha256(ast.dump(fn).encode()).hexdigest() == FORWARD_SHA256
    ]
    if not classes:
        raise ValueError("the supplied architecture has no verified DeltaNet forward")
    module = "gdn_graph"
    shutil.copyfile(Path(__file__).parents[1] / "runtime/gdn_graph.py", root / "gdn_graph.py")
    return [dict(module=module, classes=classes, batches=stage["batches"])]
