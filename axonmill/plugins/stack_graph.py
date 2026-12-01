"""Insert a graph fast path at the verified decoder loop, after mask and RoPE setup."""

import ast
import hashlib
from pathlib import Path
import shutil
from textwrap import indent


def apply(root, stage):
    if (stage.get("compact") or stage.get("fused_rope")) and not stage.get("fuse_norms"):
        raise ValueError("compact decode requires fused normalization")
    architecture = root / "architecture.py"
    source = architecture.read_text()
    definitions = ast.parse(source).body
    if stage.get("fused_rope"):
        contracts = {hashlib.sha256(ast.dump(n).encode()).hexdigest() for n in definitions
                     if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        required = {
            "b63a4b75f268261de9d58044ac01d4dd3ea394aae5f6e7248ea6eb2c7c27e084",  # rotate_half
            "03feb35dd8ce873805a7fe6d7a0694d55b8f73cea621a99f2ef4891327ee62f7",  # rotary application
            "9dce219ef69ed12275288eb6b69d836e72ee73c883944c3afb2a8b33d4670390",  # Q/G/K/V layout
        }
        if not required <= contracts:
            raise ValueError("unverified rotary or attention projection semantics")
    matches = [n for n in definitions if isinstance(n, ast.ClassDef)
               and hashlib.sha256(ast.dump(n).encode()).hexdigest() ==
               "c7adcc984fc512e2aa9f1dd9993626f11417577ac03d8d996278619eaec65c8f"]
    if len(matches) != 1:
        raise ValueError("unrecognized hybrid text decoder")
    cls = matches[0]
    forward = next(n for n in cls.body if getattr(n, "name", "") == "forward")
    loop, = [n for n in forward.body if isinstance(n, ast.For)]
    lines = source.splitlines(keepends=True)
    original = "".join(lines[loop.lineno - 1:loop.end_lineno])
    lines[loop.lineno - 1:loop.end_lineno] = [
        "        stacked = self._axon_stack(hidden_states, position_embeddings, causal_mask,\n"
        "                                   linear_attn_mask, past_key_values, use_cache, kwargs)\n"
        "        if stacked is not None:\n"
        "            hidden_states = stacked\n"
        "        else:\n", indent(original, "    ")]
    # The input architecture can be hard-linked to the original checkpoint.
    temp = root / "architecture.stack.tmp"
    temp.write_text("".join(lines))
    temp.replace(architecture)
    shutil.copyfile(Path(__file__).parents[1] / "runtime/stack_graph.py", root / "stack_graph.py")
    return [dict(module="stack_graph", decoder=cls.name, batches=stage["batches"],
                 fuse_norms=stage.get("fuse_norms", False), live_tiles=stage.get("live_tiles", False),
                 **{key: True for key in ("compact", "fused_rope") if stage.get(key)})]
