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
                    call = "query, key, value = self.qkv_prefill(mixed_qkv, self.conv1d.weight)"
                    if stage.get("normalize_qk"):
                        call = ("if seq_len >= 64:\n    " + call.replace("self.qkv_prefill", "self.normalized_qkv_prefill")
                                + "\nelse:\n    " + call)
                    node.orelse = [node.orelse[0], *ast.parse(call).body]
                    del fn.body[i + 1 : i + 3]
                    break
            if stage.get("normalize_qk"):
                chunk, = (call for call in ast.walk(fn) if isinstance(call, ast.Call)
                          and isinstance(call.func, ast.Attribute) and call.func.attr == "chunk_gated_delta_rule")
                normalize, = (arg for arg in chunk.keywords if arg.arg == "use_qk_l2norm_in_kernel")
                normalize.value = ast.parse("seq_len < 64", mode="eval").body
            if (root / "joint_prefill.safetensors").is_file():
                # The verified source calls both projections on the same hidden states.
                first, second = [i for i, n in enumerate(fn.body) if isinstance(n, ast.Assign)
                                 and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                                 and n.value.func.attr in ("in_proj_qkv", "in_proj_z")]
                separate = [fn.body[first], fn.body[second]]
                branch = ast.parse("if hidden_states.numel() // hidden_states.size(-1) > 16:"
                                   "\n    mixed_qkv, z = self.joint_prefill.parts(hidden_states)").body[0]
                branch.orelse = separate
                fn.body[first] = branch
                del fn.body[second]
            if stage.get("share_encoding"):
                if (root / "joint_prefill.safetensors").is_file():
                    raise ValueError("shared activation encoding requires separate original FP8 matrices")
                assignments = [i for i, n in enumerate(fn.body) if isinstance(n, ast.Assign)
                               and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                               and n.value.func.attr in ("in_proj_qkv", "in_proj_z")]
                first, second = assignments
                separate = [fn.body[first], fn.body[second]]
                branch = ast.parse("if not use_precomputed_states and seq_len >= 64:\n"
                                   "    mixed_qkv, z = self.prefill_input_pair(hidden_states)").body[0]
                branch.orelse = separate
                fn.body[first] = branch
                del fn.body[second]
                end = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.Assign)
                           and ast.unparse(n.targets[0]) == "core_attn_out"
                           and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                           and n.value.func.attr == "reshape")
                fn.body.insert(end, ast.parse("if not use_precomputed_states and seq_len >= 64:\n"
                                              "    return self.prefill_output(core_attn_out, z)").body[0])
            if stage.get("project_gates"):
                assignments = [ast.unparse(n.targets[0]) if isinstance(n, ast.Assign) else None for n in fn.body]
                b, a, beta, g = (assignments.index(name) for name in ("b", "a", "beta", "g"))
                if a != b + 1 or g != beta + 1:
                    raise ValueError("unsupported gate projection order")
                wide = ast.parse("if not use_precomputed_states and seq_len >= 64:\n"
                                 "    beta, g = self.prefill_gates(hidden_states)").body[0]
                wide.orelse = fn.body[b:a + 1]
                fallback = ast.parse("if use_precomputed_states or seq_len < 64:\n    pass").body[0]
                fallback.body = fn.body[beta:g + 1]
                fn.body[beta:g + 1] = [fallback]
                fn.body[b:a + 1] = [wide]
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
    if stage.get("share_encoding"):
        source = Path(__file__).parents[1] / "runtime/gdn_prefill_precision.py"
        shutil.copyfile(source, root / source.name)
        binding["share_encoding"] = True
    if stage.get("normalize_qk"):
        source = Path(__file__).parents[1] / "runtime/gdn_conv_norm.py"
        shutil.copyfile(source, root / source.name)
        binding["normalize_qk"] = True
    if stage.get("project_gates"):
        source = Path(__file__).parents[1] / "runtime/prefill_gates.py"
        shutil.copyfile(source, root / source.name)
        binding["project_gates"] = True
    if stage.get("tune_tiles"):
        binding["tune_tiles"] = True
    return [binding]
