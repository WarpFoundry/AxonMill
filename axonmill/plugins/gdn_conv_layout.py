"""Lower verified causal prefill into the three input layouts used by recurrence."""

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
            # The pinned prefill branch first updates request convolution state.
            # Keep that operation, replace the convolution and eliminate the split.
            for i, node in enumerate(fn.body):
                if (
                    isinstance(node, ast.If)
                    and ast.unparse(node.test) == "use_precomputed_states"
                    and node.orelse
                ):
                    node.body.extend(fn.body[i + 1 : i + 3])
                    node.orelse = [
                        node.orelse[0],
                        *ast.parse(
                            "query, key, value = self.qkv_prefill(mixed_qkv, self.conv1d.weight)"
                        ).body,
                    ]
                    del fn.body[i + 1 : i + 3]
                    break
            filename = root / f"layout_{cls.name}.py"
            filename.write_text(
                "from __future__ import annotations\n" + ast.unparse(fn) + "\n"
            )
            classes.append(cls.name)
    if not classes:
        raise ValueError("unsupported DeltaNet convolution or state ordering")
    shutil.copyfile(
        Path(__file__).parents[1] / "runtime/gdn_conv_layout.py",
        root / "gdn_conv_layout.py",
    )
    binding = dict(module="gdn_conv_layout", classes=classes)
    if stage.get("tune_tiles"):
        binding["tune_tiles"] = True
    return [binding]
