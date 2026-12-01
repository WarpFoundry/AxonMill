"""Capture projections around the model's verified gated attention interface."""

import ast
import hashlib
from pathlib import Path
import shutil


def apply(root, stage):
    contracts = {hashlib.sha256(ast.dump(n).encode()).hexdigest(): n.name
                 for n in ast.parse((root / "architecture.py").read_text()).body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    decoder = contracts.get("168dfcde56366044b6d86a7e675bda72004c9eaed532acd088ad94ceae9683a5")
    attention = contracts.get("9dce219ef69ed12275288eb6b69d836e72ee73c883944c3afb2a8b33d4670390")
    if not decoder or not attention or "03feb35dd8ce873805a7fe6d7a0694d55b8f73cea621a99f2ef4891327ee62f7" not in contracts:
        raise ValueError("unrecognized gated attention, decoder residual or RoPE contract")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/attention_graph.py", root / "attention_graph.py")
    return [dict(module="attention_graph", decoder=decoder, attention=attention, batches=stage["batches"])]
