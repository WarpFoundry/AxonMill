"""Fuse the residual, post-attention RMS and MLP input cast of a verified decoder."""

import ast
import hashlib
from pathlib import Path
import shutil


def apply(root, stage):
    source = ast.parse((root / "architecture.py").read_text())
    contracts = {hashlib.sha256(ast.dump(node).encode()).hexdigest(): node
                 for node in source.body if isinstance(node, ast.ClassDef)}
    decoder = contracts.get("168dfcde56366044b6d86a7e675bda72004c9eaed532acd088ad94ceae9683a5")
    if decoder is None or "fa3001ea98e73f206f08992798e07805b244268f049f02b8009ff4b49e5905bf" not in contracts:
        raise ValueError("prefill residual requires verified decoder and RMS operations")
    method = next(node for node in decoder.body if getattr(node, "name", None) == "forward")
    index = next(i for i, node in enumerate(method.body) if ast.unparse(node) == "hidden_states = residual + hidden_states")
    method.body[index:index] = ast.parse(
        "if hidden_states.dtype == residual.dtype == torch.bfloat16 and hidden_states.size(1) >= 64 and hidden_states.is_contiguous() and residual.is_contiguous():\n"
        "    return self.prefill_residual(residual, hidden_states)"
    ).body
    (root / "residual_forward.py").write_text("from __future__ import annotations\n" + ast.unparse(method) + "\n")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/prefill_residual.py", root / "prefill_residual.py")
    return [dict(module="prefill_residual", decoder=decoder.name)]
