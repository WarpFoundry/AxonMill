"""Group compatible same-input cached projections from a pinned attention contract."""

import ast
import hashlib
from pathlib import Path
import shutil


class ProjectionCalls(ast.NodeTransformer):
    def visit_Call(self, node):
        call = node.func
        if (isinstance(call, ast.Attribute) and isinstance(call.value, ast.Name) and call.value.id == "self"
                and call.attr in ("q_proj", "k_proj", "v_proj") and len(node.args) == 1
                and isinstance(node.args[0], ast.Name) and node.args[0].id == "hidden_states"):
            return ast.copy_location(ast.Name(id=call.attr + "_output", ctx=ast.Load()), node)
        return self.generic_visit(node)


def apply(root, stage):
    tree = ast.parse((root / "architecture.py").read_text())
    classes = {hashlib.sha256(ast.dump(n).encode()).hexdigest(): n for n in tree.body if isinstance(n, ast.ClassDef)}
    attention = classes.get("9dce219ef69ed12275288eb6b69d836e72ee73c883944c3afb2a8b33d4670390")
    if not attention:
        raise ValueError("unrecognized grouped Q/K/V input contract")
    forward = next(fn for fn in attention.body if isinstance(fn, ast.FunctionDef) and fn.name == "forward")
    fn = ProjectionCalls().visit(forward)
    fn.body[:0] = ast.parse("q_proj_output, k_proj_output, v_proj_output = self.grouped_decode_inputs(hidden_states)").body
    (root / "grouped_attention_forward.py").write_text("from __future__ import annotations\n" + ast.unparse(fn) + "\n")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/grouped_decode.py", root / "grouped_decode.py")
    return [dict(module="grouped_decode", attention=attention.name)]
