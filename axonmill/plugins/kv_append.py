"""Install request-local K/V append buffers for validated full attention."""

import ast
import hashlib
from pathlib import Path
import shutil


def apply(root, stage):
    block = stage["block_tokens"]
    if type(block) is not int or block <= 0:
        raise ValueError("block_tokens must be a positive integer")
    tree = ast.parse((root / "architecture.py").read_text())
    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)
               and hashlib.sha256(ast.dump(n).encode()).hexdigest()
               == "9dce219ef69ed12275288eb6b69d836e72ee73c883944c3afb2a8b33d4670390"]
    if not classes:
        raise ValueError("no validated dynamic-cache full-attention call sites")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/kv_append.py", root / "kv_append.py")
    return [dict(module="kv_append", classes=classes, block_tokens=block)]
