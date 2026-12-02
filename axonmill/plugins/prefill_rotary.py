"""Lower measured cache and eager attention preparation in the staged model."""

from pathlib import Path
import shutil
from textwrap import indent

from ..source import digest


def branch(path, first, last, condition, fused):
    source = path.read_text()
    lines = source.splitlines(keepends=True)
    start, = [i for i, line in enumerate(lines) if line.lstrip().startswith(first)]
    stop, = [i for i, line in enumerate(lines) if line.lstrip().startswith(last) and i >= start]
    pad = lines[start][:-len(lines[start].lstrip())]
    old = "".join(lines[start:stop+1])
    block = indent("if " + condition + ":\n    " + fused + "\nelse:\n", pad) + indent(old, "    ")
    tmp = path.with_suffix(".tmp")
    new = "".join([*lines[:start], block, *lines[stop+1:]])
    compile(new, str(path), "exec")
    tmp.write_text(new)
    tmp.replace(path)


def apply(root, stage):
    runtime = Path(__file__).parents[1] / "runtime/prefill_rotary.py"
    paths = [root / "text_prefill.py", root / "grouped_attention_forward.py"]
    if (digest(runtime) != stage["kernel_sha256"]
            or any(digest(p) != stage["inputs"][p.name] for p in paths)):
        raise ValueError("the measured rotary preparation inputs have changed")
    branch(paths[0], "paired = self.project(layer.q_proj", 'self.saved[index] = ("full"',
           "layer.prefill_rotary.supports(self.batch, length, rope)",
           "q, k, v, gate = layer.prefill_rotary.graph(self, layer, a, rope, index)")
    branch(paths[1], "query_states = self.q_norm", "query_states, key_states = apply_rotary",
           "(len(input_shape) == 2 and q_proj_output.dtype == torch.bfloat16 and self.prefill_rotary.supports(*input_shape, position_embeddings)"
           " and all(x.is_contiguous() for x in (q_proj_output, k_proj_output, v_proj_output)))",
           "query_states, key_states, value_states = self.prefill_rotary.eager(q_proj_output, k_proj_output, v_proj_output, position_embeddings)")
    shutil.copyfile(runtime, root / runtime.name)
    return [dict(module="prefill_rotary", **{k: stage[k] for k in ("bounds", "dim", "rotary", "q_heads", "kv_heads")})]
