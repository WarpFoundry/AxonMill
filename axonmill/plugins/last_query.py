"""Verify the last decoder and selective-logit consumer before narrowing the final query."""

import ast
import hashlib
from pathlib import Path
import shutil


def apply(root, stage):
    tree = ast.parse((root / "architecture.py").read_text())
    contracts = {hashlib.sha256(ast.dump(n).encode()).hexdigest(): n.name
                 for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    decoder = contracts.get("168dfcde56366044b6d86a7e675bda72004c9eaed532acd088ad94ceae9683a5")
    attention = contracts.get("9dce219ef69ed12275288eb6b69d836e72ee73c883944c3afb2a8b33d4670390")
    consumers = [n.name for n in tree.body if isinstance(n, ast.ClassDef)
                 for f in n.body if isinstance(f, ast.FunctionDef) and f.name == "forward"
                 and hashlib.sha256(ast.dump(f).encode()).hexdigest() ==
                 "1ac3a5b02df323d1e87f0df78f1f5822c9c22d7b1061913bfc28391875a5501f"]
    if not decoder or not attention or len(consumers) != 1:
        raise ValueError("unknown final attention, residual, or selective-logit contract")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/last_query.py", root / "last_query.py")
    return [dict(module="last_query", decoder=decoder, attention=attention, model=consumers[0])]
