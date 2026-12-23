"""Normalize two trusted offline graph formats into an ordered gated block plan."""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import onnx
from onnx import TensorProto as T, helper as H
from safetensors.torch import save_file, load_file

from .tail_policy import PREFILL_TAILS, block_modes

DOMAIN = "org.axonmill.decoder"
WEIGHTS = "model.safetensors"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def from_export(program):
    """Translate dataflow, preserving parameter identity and explicit residual edges."""
    import torch
    aten, custom = torch.ops.aten, torch.ops.axonmill
    ops = {
        aten.embedding.default: ("Gather", 2, ()),
        aten.linear.default: ("Gemm", 2, ()),
        aten.add.Tensor: ("Add", 2, ()),
        aten.mul.Tensor: ("Mul", 2, ()),
        aten.silu.default: ("Swish", 1, ()),
        custom.unit_rms.default: ("UnitRMS", 2, ("eps",)),
        custom.delta_filter.default: ("DeltaFilter", 8, ("key", "eps")),
        custom.gated_gqa.default: ("GatedGQA", 5, ("span", "theta", "eps")),
    }
    sig = program.graph_signature
    require(len(sig.user_inputs) == len(sig.user_outputs) == 1, "expected one sequence and logits")
    ids, = sig.user_inputs
    logits, = sig.user_outputs
    by_name = {n.name: n for n in program.graph.nodes}
    x, y = (by_name[k].meta["val"] for k in (ids, logits))
    require(x.ndim == 1 and x.dtype == torch.int64 and y.ndim == 2 and
            y.shape[0] == x.shape[0] and y.dtype == torch.bfloat16, "invalid decoder signature")
    nodes, weights, activations = [], {}, []
    for node in program.graph.nodes:
        if node.op == "placeholder":
            if node.name != ids:
                if not node.users and node.name in sig.inputs_to_buffers:
                    continue
                key = sig.inputs_to_parameters[node.name]
                weights[node.name] = program.state_dict[key].detach().contiguous()
            continue
        if node.op == "output":
            require(node.args == ((by_name[logits],),), "unexpected graph output")
            continue
        require(node.op == "call_function" and node.target in ops and not node.kwargs,
                f"unsupported operation {node.target}")
        value = node.meta["val"]
        require(value.dtype == torch.bfloat16 and value.ndim == 2 and value.shape[0] == x.shape[0]
                and type(value.shape[1]) is int and value.shape[1] > 0,
                f"invalid activation {node.name}")
        if node.name != logits:
            activations.append((node.name, value.shape[1]))
        op, count, names = ops[node.target]
        inputs = [n.name for n in node.args[:count]]
        attrs = dict(zip(names, node.args[count:], strict=True))
        if op == "Gemm":
            attrs["transB"] = 1
        nodes.append(H.make_node(op, inputs, [node.name], domain=DOMAIN if names else "", **attrs))
    rows = x.shape[0]
    symbolic = isinstance(rows, torch.SymInt)
    if symbolic:
        limits = program.range_constraints[rows.node.expr]
        require(int(limits.lower) == 1 and int(limits.upper) <= 8192, "unsupported token range")
        rows = "tokens"
    graph = H.make_graph(nodes, "gated_blocks", [H.make_tensor_value_info(ids, T.INT64, [rows])],
                         [H.make_tensor_value_info(logits, T.BFLOAT16, [rows, y.shape[1]])])
    for name, width in activations:
        graph.value_info.append(H.make_tensor_value_info(name, T.BFLOAT16, [rows, width]))
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 24), H.make_opsetid(DOMAIN, 1)])
    if symbolic:
        H.set_model_props(model, {"axonmill.max_tokens": str(limits.upper)})
    return model, weights


def write_onnx(program, path):
    """Use one contiguous external data file, also readable as SafeTensors."""
    model, weights = from_export(program)
    storage = path.parent / WEIGHTS
    require(not storage.exists() and not path.exists(), "output exists")
    save_file(weights, storage)
    for tensor in initializers(storage):
        model.graph.initializer.append(tensor)
    onnx.save(model, path)
    onnx.checker.check_model(str(path))


def initializers(storage):
    with storage.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        require(0 < size <= 16 << 20, "unexpected tensor header")
        entries = json.loads(f.read(size))
    for name, desc in entries.items():
        start, end = desc["data_offsets"]
        t = T(name=name, dims=desc["shape"], data_type={"BF16": T.BFLOAT16, "F32": T.FLOAT}[desc["dtype"]],
              data_location=T.EXTERNAL)
        for key, value in (("location", WEIGHTS), ("offset", size+8+start), ("length", end-start)):
            t.external_data.add(key=key, value=str(value))
        yield t


def read_graph(path):
    if path.suffix == ".pt2":
        import torch
        from . import hybrid_export
        return from_export(torch.export.load(path))
    require(path.suffix == ".onnx", "expected .pt2 or .onnx")
    model = onnx.load(path, load_external_data=False)
    storage = path.parent / WEIGHTS
    require(list(model.graph.initializer) == list(initializers(storage)), "invalid external tensor bindings")
    onnx.checker.check_model(str(path))
    return model, load_file(storage)


def dependency_order(graph, sources, output):
    """Validate SSA before ordering independent producers by consumer operand."""
    producers = {}
    for node in graph.node:
        require(len(node.output) == 1 and node.output[0] and
                node.output[0] not in sources and node.output[0] not in producers,
                "invalid or duplicate output")
        require(all(edge in sources or edge in producers for edge in node.input),
                "unknown or forward edge")
        producers[node.output[0]] = node
    require(output in producers, "missing logits producer")

    # Decoder depth may exceed the interpreter recursion limit. Visit shared
    # residual branches once, without commuting inputs or changing bindings.
    stack = [(output, False)]
    visited = set()
    ordered = []
    while stack:
        name, ready = stack.pop()
        if name in visited or name in sources:
            continue
        node = producers[name]
        if ready:
            visited.add(name)
            ordered.append(node)
        else:
            stack.append((name, True))
            stack.extend((edge, False) for edge in reversed(node.input))
    require(len(ordered) == len(producers), "unreachable operators")
    return ordered


def lower(model, weights):
    """Consume every operator once. Additional or rewired edges fail closed."""
    import torch
    graph = model.graph
    require([(i.domain, i.version) for i in model.opset_import] == [("", 24), (DOMAIN, 1)]
            and not model.functions and not graph.sparse_initializer, "unsupported graph version")
    ids, = graph.input
    logits, = graph.output
    x, y = ids.type.tensor_type, logits.type.tensor_type
    axis, = x.shape.dim
    require(len(y.shape.dim) == 2 and y.shape.dim[0] == axis, "mismatched sequence axis")
    if axis.dim_param:
        require(axis.dim_param == "tokens", "unknown sequence axis")
        limit, = model.metadata_props
        require(limit.key == "axonmill.max_tokens" and limit.value.isdecimal(), "missing token bound")
        rows = int(limit.value)
    else:
        rows = axis.dim_value
    require(x.elem_type == T.INT64 and y.elem_type == T.BFLOAT16 and 1 <= rows <= 8192,
            "invalid decoder signature")
    used = set()
    values = set(weights)
    require(ids.name and ids.name not in values, "invalid sequence input")
    values.add(ids.name)
    ordered = dependency_order(graph, values, logits.name)
    nodes = iter(ordered)

    def take(op, *edges, attrs=()):
        n = next(nodes, None)
        require(n is not None and n.op_type == op and n.domain == (DOMAIN if attrs else "")
                and len(n.input) == len(edges) and len(n.output) == 1 and n.output[0]
                and n.output[0] not in values, f"expected {op}")
        values.add(n.output[0])
        attributes = {a.name: H.get_attribute_value(a) for a in n.attribute}
        expected = set(attrs) if op != "Gemm" else {"transB"}
        require(len(n.attribute) == len(expected) and attributes.keys() == expected
                and (op != "Gemm" or attributes["transB"] == 1)
                and all(type(v) is (float if k in ("theta", "eps") else int)
                        and math.isfinite(v) and v > 0 for k, v in attributes.items()),
                f"invalid {op} attributes")
        for edge, actual in zip(edges, n.input):
            if isinstance(edge, tuple):
                owner, role = edge
                require(actual in weights and actual not in used, f"invalid {role} binding")
                dtype = torch.float32 if role in ("rate", "scale") else torch.bfloat16
                rank = (3 if role == "filter" else 1 if role in
                        ("input", "post", "norm", "qn", "kn", "bias", "rate", "scale") else 2)
                tensor = weights[actual]
                require(tensor.dtype == dtype and tensor.ndim == rank and all(tensor.shape),
                        f"invalid {role} storage, expected rank {rank} {dtype}")
                used.add(actual)
                owner[role] = actual
            else:
                require(edge == actual, f"unexpected {op} edge")
        return n.output[0], attributes

    plan = dict(model_type="muxrt_blocks_v1", architectures=["GatedHybridDecoder"], blocks=[])
    state, _ = take("Gather", (plan, "embedding"), ids.name)
    vocab, width = weights[plan["embedding"]].shape
    require(y.shape.dim[1].dim_value == vocab, "invalid logits shape")
    dims = dict(hidden_size=width, vocab_size=vocab, max_position_embeddings=rows,
                attention_bias=False, attn_output_gate=True, hidden_act="silu", tie_word_embeddings=True)
    plan["dimensions"] = dims

    def shapes(owner, **expected):
        for role, shape in expected.items():
            require(tuple(weights[owner[role]].shape) == shape, f"invalid {role} shape")

    def agree(**fields):
        for name, value in fields.items():
            require(dims.setdefault(name, value) == value, f"inconsistent {name}")

    def norm(owner, role):
        value, a = take("UnitRMS", state, (owner, role), attrs=("eps",))
        agree(rms_norm_eps=a["eps"])
        return value

    kinds = [n.op_type for n in ordered if n.op_type in ("DeltaFilter", "GatedGQA")]
    require(1 < len(kinds) <= 256 and len(set(kinds)) == 2, "expected mixed decoder")
    for kind in kinds:
        block = {}
        plan["blocks"].append(block)
        h = norm(block, "input")

        def linear(src, role):
            return take("Gemm", src, (block, role))[0]

        if kind == "DeltaFilter":
            block["kind"] = "delta"
            projections = [linear(h, r) for r in ("qkv", "z", "a", "b")]
            params = [(block, r) for r in ("filter", "bias", "rate", "scale")]
            y, a = take(kind, *projections, *params, attrs=("key", "eps"))
            heads = weights[block["bias"]].numel()
            value = heads * weights[block["scale"]].numel()
            packed = weights[block["qkv"]].size(0)
            keys, remainder = divmod(packed - value, 2 * a["key"])
            require(keys > 0 and not remainder and heads % keys == 0, "invalid grouped delta projection")
            agree(linear_num_key_heads=keys, linear_num_value_heads=heads,
                  linear_key_head_dim=a["key"], linear_value_head_dim=weights[block["scale"]].numel(),
                  linear_conv_kernel_dim=weights[block["filter"]].shape[-1], rms_norm_eps=a["eps"])
            mixed = linear(y, "out")
            shapes(block, qkv=(packed, width), z=(value, width), a=(heads, width),
                   b=(heads, width), filter=(packed, 1, dims["linear_conv_kernel_dim"]),
                   rate=(heads,), out=(width, value))
        else:
            block["kind"] = "gqa"
            projections = [linear(h, r) for r in ("q", "k", "v")]
            y, a = take(kind, *projections, (block, "qn"), (block, "kn"), attrs=("span", "theta", "eps"))
            dim = weights[block["qn"]].numel()
            agree(head_dim=dim, num_attention_heads=weights[block["q"]].size(0)//(2*dim),
                  num_key_value_heads=weights[block["k"]].size(0)//dim, rms_norm_eps=a["eps"],
                  rope_parameters=dict(rope_type="default", rope_theta=a["theta"],
                                       partial_rotary_factor=a["span"]/dim))
            mixed = linear(y, "o")
            heads, kv = dims["num_attention_heads"], dims["num_key_value_heads"]
            require(heads and kv and heads % kv == 0 and a["span"] <= dim and a["span"] % 2 == 0,
                    "invalid attention grouping or rotary span")
            shapes(block, q=(2 * heads * dim, width), k=(kv * dim, width), v=(kv * dim, width),
                   kn=(dim,), o=(width, heads * dim))
        state, _ = take("Add", state, mixed)
        h = norm(block, "post")
        gate, _ = take("Swish", linear(h, "gate"))
        product, _ = take("Mul", gate, linear(h, "up"))
        state, _ = take("Add", state, linear(product, "down"))
        agree(intermediate_size=weights[block["gate"]].size(0))
        inner = dims["intermediate_size"]
        shapes(block, input=(width,), post=(width,), gate=(inner, width),
               up=(inner, width), down=(width, inner))
    output, _ = take("Gemm", norm(plan, "norm"), plan["embedding"])
    shapes(plan, norm=(width,))
    require(output == logits.name and next(nodes, None) is None and used == weights.keys(),
            "unconsumed graph outputs or parameters")
    verify_activations(graph, ordered, weights, axis)
    check_block_dimensions(dims)
    return plan


def check_block_dimensions(dims):
    """Validate muxrt_blocks_v1 geometry before publishing either graph format."""
    # Keep these limits specific to the native gated-block target.
    for name, limit, alignment in (
        ("vocab_size", 1 << 20, 1),
        ("hidden_size", 65536, 16),
        ("intermediate_size", 65536, 16),
        ("num_attention_heads", 256, 1),
        ("num_key_value_heads", 256, 1),
        ("head_dim", 256, 16),
        ("linear_num_key_heads", 256, 1),
        ("linear_num_value_heads", 256, 1),
        ("linear_key_head_dim", 256, 32),
        ("linear_value_head_dim", 256, 16),
        ("linear_conv_kernel_dim", 32, 1),
    ):
        size = dims[name]
        require(0 < size <= limit and size % alignment == 0,
                f"invalid muxrt_blocks_v1 {name}: {size}")
    require(dims["linear_conv_kernel_dim"] > 1, "invalid linear_conv_kernel_dim")
    # The native reader reconstructs an integer span from the JSON fraction.
    span = dims["head_dim"] * dims["rope_parameters"]["partial_rotary_factor"]
    require(2 <= span <= dims["head_dim"] and span % 2 == 0, "invalid rotary span")


def verify_activations(graph, ordered, weights, axis):
    """Infer each validated operator's result independently of exporter metadata."""
    widths = {}
    for node in ordered:
        inputs = node.input
        if node.op_type == "Gather":
            width = weights[inputs[0]].size(1)
        elif node.op_type == "Gemm":
            width = weights[inputs[1]].size(0)
        elif node.op_type == "DeltaFilter":
            width = widths[inputs[1]]  # Output has the shape of the value gate.
        elif node.op_type == "GatedGQA":
            width = widths[inputs[0]] // 2  # Query and output gate are interleaved.
        else:
            require(node.op_type in ("UnitRMS", "Swish", "Mul", "Add"), "unknown activation")
            width = widths[inputs[0]]
        widths[node.output[0]] = width

    # Older exports have no intermediate annotations. Check every supplied
    # declaration by name, including redundant declarations on the logits.
    for info in graph.value_info:
        expected = widths.pop(info.name, None)
        tensor = info.type.tensor_type
        dims = tensor.shape.dim
        require(expected is not None and tensor.elem_type == T.BFLOAT16 and len(dims) == 2
                and dims[0] == axis and dims[1].dim_value == expected,
                f"invalid activation declaration {info.name}")


def configure_tails(plan, policy, *, graph_rounding=False):
    """Annotate projection order after lowering. Leave old artifacts unchanged by default."""
    if graph_rounding:
        for block in plan["blocks"]:
            block["rounding"] = "graph"
    if policy is None:
        return
    require(policy in PREFILL_TAILS, "invalid prefill tail policy")
    modes = block_modes(policy)
    for block in plan["blocks"]:
        block["prefill_tail"] = modes[block["kind"]]


def compile_graph(path, tokenizer, output, *, prefill_tail=None, graph_rounding=False):
    model, weights = read_graph(path)
    plan = lower(model, weights)
    configure_tails(plan, prefill_tail, graph_rounding=graph_rounding)
    require(not output.exists(), "destination exists")
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "artifact"
        stage.mkdir()
        save_file(weights, stage / WEIGHTS)
        shutil.copyfile(tokenizer, stage / "tokenizer.json")
        (stage / "config.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
        stage.rename(output)


def main(argv=None, *, prog=None):
    cli = argparse.ArgumentParser(prog=prog, description=__doc__)
    cli.add_argument("graph", type=Path)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--graph-rounding", action="store_true", help="preserve graph gate and rotary rounding")
    cli.add_argument("--prefill-tail", choices=PREFILL_TAILS)
    args = cli.parse_args(argv)
    compile_graph(args.graph, args.tokenizer, args.output, prefill_tail=args.prefill_tail,
                  graph_rounding=args.graph_rounding)


if __name__ == "__main__":
    main()
