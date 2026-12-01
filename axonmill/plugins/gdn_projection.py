"""Pack same-input DeltaNet projections for the verified BF16 block."""

import ast
import hashlib
from pathlib import Path
import shutil

from .gdn_graph import FORWARD_SHA256


def apply(root, stage):
    classes = []
    for cls in ast.parse((root / "architecture.py").read_text()).body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for fn in cls.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name != "forward":
                continue
            if hashlib.sha256(ast.dump(fn).encode()).hexdigest() != FORWARD_SHA256:
                continue
            names = {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"}
            body = []
            for node in fn.body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    func = node.value.func
                    if isinstance(func, ast.Attribute) and func.attr in names:
                        if func.attr == "in_proj_qkv":
                            body.extend(
                                ast.parse(
                                    "mixed_qkv, z, b, a = self.packed_inputs(hidden_states).split(self.packed_widths, dim=-1)"
                                ).body
                            )
                        continue
                body.append(node)
            fn.body = body
            (root / f"packed_{cls.name}.py").write_text(
                "from __future__ import annotations\n" + ast.unparse(fn) + "\n"
            )
            classes.append(cls.name)
    if not classes:
        raise ValueError("no verified DeltaNet input projections")
    shutil.copyfile(
        Path(__file__).parents[1] / "runtime/gdn_projection.py",
        root / "gdn_projection.py",
    )
    return [dict(module="gdn_projection", classes=classes)]
