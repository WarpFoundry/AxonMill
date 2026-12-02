"""Lower gated attention prefill into the staged eager and captured model paths."""

from pathlib import Path
import shutil

from ..source import digest


def rewrite(path, replacements):
    source = path.read_text()
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError(f"unexpected attention lowering site in {path.name}")
        source = source.replace(before, after)
    compile(source, str(path), "exec")
    staged = path.with_suffix(".tmp")
    staged.write_text(source)
    staged.replace(path)


def apply(root, stage):
    runtime = Path(__file__).parents[1] / "runtime/attention_output.py"
    if (digest(Path(__file__)) != stage["compiler_sha256"] or digest(runtime) != stage["kernel_sha256"]
            or any(digest(root / name) != sha for name, sha in stage["inputs"].items())):
        raise ValueError("the measured attention stage inputs have changed")
    # The mask layout belongs to the active forward call. Nested forwards restore
    # the caller's layout, including its lazily computed packed-to-padded inverse.
    rewrite(root / "varlen_attention.py", [
        ("    layout = None\n    split_decode", """    layout = None
    mapped = None

    def output_layout():
        nonlocal mapped
        if layout is None or layout[1] is None:
            return None
        if mapped is None:
            (batch, width), indices, _, _ = layout
            inverse = indices.new_full((batch * width,), -1, dtype=torch.int32)
            inverse[indices] = torch.arange(len(indices), device=indices.device, dtype=torch.int32)
            mapped = layout, inverse
        return mapped

    split_decode"""),
        ("        nonlocal layout\n", "        nonlocal layout, mapped\n"),
        ("        previous = layout\n", "        previous = layout, mapped\n"),
        ("            layout = None\n", "            layout = mapped = None\n"),
        ("            layout = previous\n", "            layout, mapped = previous\n"),
        ("        layer.forward = MethodType(method, layer)",
         "        layer._axon_output_layout = output_layout\n        layer.forward = MethodType(method, layer)"),
    ])
    rewrite(root / "grouped_attention_forward.py", [
        ("    gate = gate.reshape(*input_shape, -1)\n", ""),
        ("    attention_interface: Callable", """    if not kwargs.get("output_attentions"):
        packed_output = self.prefill_output.packed(self, query_states, key_states, value_states, gate)
        if packed_output is not None:
            return packed_output, None
    attention_interface: Callable"""),
        ("    attn_output = attn_output.reshape(*input_shape, -1).contiguous()", """    if (self.prefill_output.supports(gate) and attn_output.shape == gate.shape
            and attn_output.dtype == gate.dtype and attn_output.stride(-1) == 1):
        return self.prefill_output.project(self.o_proj, attn_output, gate), attn_weights
    gate = gate.reshape(*input_shape, -1)
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()"""),
    ])
    rewrite(root / "text_prefill.py", [
        ('        gated = self.buffer("attn_gated", y.shape)', '''        if layer.prefill_output.supports(gate):
            codes = self.buffer("codes", (self.batch * length, gate.size(2) * d), torch.float8_e4m3fn)
            # Triton's driver inspects pointer arguments. Use a graph-owned
            # address allocated by the eager warmup under the fixed CUDA pool.
            context = self.buffer("raw_attention_output", y.shape)
            context.copy_(y)
            layer.prefill_output.encode(context.view_as(gate), gate, codes)
            return self.project(layer.o_proj, codes, "attn_out")
        gated = self.buffer("attn_gated", y.shape)'''),
    ])
    shutil.copyfile(runtime, root / runtime.name)
    return [dict(module="attention_output", **{k: stage[k] for k in ("bounds", "heads", "kv_heads", "dim")})]
