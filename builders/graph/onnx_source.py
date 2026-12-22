"""Shared ONNX source validation for the installed and standalone builders."""
import hashlib
import json
import math
import os
from pathlib import Path
import re


def _revision(path):
    info = path.stat() if isinstance(path, Path) else os.fstat(path.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _extent(revision, tensor, encoding):
    fields = {}
    for entry in tensor.external_data:
        if entry.key in ("offset", "length"):
            if entry.key in fields or not re.fullmatch(r"[0-9]+", entry.value):
                raise ValueError(f"{tensor.name}: invalid external weight range")
            fields[entry.key] = int(entry.value)
    offset = fields.get("offset", 0)
    label, width = encoding
    size = width * math.prod(tensor.dims)
    if fields.get("length", revision[2]-offset) != size or offset + size > revision[2]:
        raise ValueError(f"{tensor.name}: wrong external {label} extent")
    return offset, size


def _chunks(file, revision, tensor, limit, offset, size):
    # Read checked row-major bytes without populating protobuf raw_data.
    with file.open("rb") as stream:
        if _revision(stream) != revision:
            raise ValueError("external weight changed after validation")
        stream.seek(offset)
        while size:
            data = stream.read(min(size, limit))
            if not data:
                raise ValueError(f"{tensor.name}: truncated external weight")
            yield data
            size -= len(data)
            del data
        if _revision(stream) != revision or _revision(file) != revision:
            raise ValueError("external weight changed while reading")


def _row_contract(model, requested):
    # A symbolic ONNX dim_param alone does not encode numeric bounds.
    entries = [entry.value for entry in model.metadata_props if entry.key == "muxrt.graph.row_range"]
    if not entries:
        return
    if len(entries) != 1 or requested is None:
        raise ValueError("expected one ONNX row contract and explicit --row-range")
    bounds = json.loads(entries[0])
    if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(n) is not int for n in bounds)
            or not 1 <= bounds[0] <= requested[0] < requested[1] <= bounds[1] <= 262144):
        raise ValueError("requested row range exceeds ONNX export constraints or invalid bounds")


def load_graph(path, minimum=23, *, row_range=None, bindings=None):
    """Return the graph and a reader bound to its validated external files."""
    import onnx

    path = Path(path)
    revision = _revision(path)
    model = onnx.load(path, load_external_data=False)
    _row_contract(model, row_range)
    versions = [v.version for v in model.opset_import if not v.domain]
    if minimum == 23 and len(model.opset_import) != 1:
        raise ValueError("expected only the standard ONNX domain")
    if len(versions) != 1 or not minimum <= versions[0] <= 23 or model.functions:
        raise ValueError(f"expected ONNX opset {minimum}..23")
    graph = model.graph
    if bindings is not None:
        bindings.check_onnx(model)
    if graph.sparse_initializer or (bindings is None and any(n.domain for n in graph.node)):
        raise ValueError("expected dense initializers and standard ONNX operations")
    inputs = {x.name for x in graph.input}
    encodings = {onnx.TensorProto.BFLOAT16: ("BF16", 2), onnx.TensorProto.FLOAT16: ("FP16", 2),
                 onnx.TensorProto.FLOAT: ("FP32", 4)}

    extents = {}
    checked = {}
    for tensor in graph.initializer:
        if tensor.name in inputs:
            raise ValueError("overridable initializer")
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        locations = [e.value for e in tensor.external_data if e.key == "location"]
        if len(locations) != 1 or not locations[0]:
            raise ValueError("missing or duplicate external weight location")
        name = locations[0]
        file = path.parent/name
        if Path(name).is_absolute() or ".." in Path(name).parts or not file.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError("external weight outside graph directory")
        if name not in checked:
            if not file.is_file():
                raise ValueError("missing external weight file")
            checked[name] = _revision(file)
            if re.fullmatch(r"[0-9a-f]{64}\.data", name):
                with file.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != file.stem:
                        raise ValueError("external weight digest mismatch")
        if tensor.data_type in encodings:
            extents[tensor.name] = _extent(checked[name], tensor, encodings[tensor.data_type])
    # Check by path so large inline models need no second Python serialization.
    onnx.checker.check_model(str(path))
    if _revision(path) != revision:
        raise ValueError("ONNX graph changed during validation")

    def read(tensor, *, chunk_bytes):
        if tensor.data_type not in encodings or chunk_bytes <= 0:
            raise ValueError("invalid ONNX weight encoding or chunk size")
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            data = onnx.numpy_helper.to_array(tensor)
            view = memoryview(data.view("u1")).cast("B")
            return (view[i:i+chunk_bytes] for i in range(0, len(view), chunk_bytes))
        name = next(e.value for e in tensor.external_data if e.key == "location")
        file = path.parent/name
        if _revision(file) != checked[name]:
            raise ValueError("external weight changed after validation")
        return _chunks(file, checked[name], tensor, chunk_bytes, *extents[tensor.name])

    return graph, read


def _rotary_chunks(initializer, tensor, limit=4 << 20):
    """Expand each BF16 half-table row without decoding its numeric values."""
    import numpy as np

    row_bytes = 2*tensor.dims[2]
    rows = limit // (2*row_bytes)
    if not rows:
        raise ValueError("rotary chunk must fit one expanded row")
    for data in initializer(tensor, chunk_bytes=rows*row_bytes):
        half = np.frombuffer(data, dtype=np.uint8).reshape(-1, row_bytes)
        yield memoryview(np.tile(half, (1, 2))).cast("B")
        del half, data


def _filter_bytes(initializer, tensor):
    import numpy as np

    # Transpose BF16 bits exactly, with bounded staging for small depthwise kernels.
    if tensor.dims[0]*tensor.dims[2]*2 > 4 << 20:
        raise ValueError("depthwise filter exceeds 4 MiB")
    raw = b"".join(initializer(tensor, chunk_bytes=4 << 20))
    return np.frombuffer(raw, dtype="<u2").reshape(tensor.dims[0], tensor.dims[2]).T.tobytes()


def onnx_graph(path, *, row_range=None, bindings=None):
    import onnx

    from .ir import SourceGraph, validate_row_range

    validate_row_range(row_range)
    g, initializer = load_graph(path, minimum=13, row_range=row_range, bindings=bindings)
    graph, refs = SourceGraph(), {}
    x, = g.input
    y, = g.output
    tokens = x.type.tensor_type.elem_type in (onnx.TensorProto.INT32, onnx.TensorProto.INT64)
    shape = [d.dim_value for d in x.type.tensor_type.shape.dim]
    output_shape = [d.dim_value for d in y.type.tensor_type.shape.dim]
    if row_range:
        source, result = x.type.tensor_type.shape.dim, y.type.tensor_type.shape.dim
        if (tokens or len(source) != 2 or len(result) != 2 or not source[0].dim_param
                or source[0].dim_param != result[0].dim_param or not shape[1] or not output_shape[1]):
            raise ValueError("expected one shared symbolic row dimension")
        shape[0] = output_shape[0] = row_range[1]
    if y.type.tensor_type.elem_type != onnx.TensorProto.BFLOAT16:
        raise ValueError("expected BF16 output")
    if tokens and len(shape) != 1:
        raise ValueError("expected token vector")
    if not tokens:
        if x.type.tensor_type.elem_type != onnx.TensorProto.BFLOAT16:
            raise ValueError("expected BF16 input")
        refs[x.name] = graph.input(x.name, shape)
    # Keep layout-only values separate from native matrix references. An
    # unsupported consumer cannot silently drop a batch or reinterpret a table.
    tables, batched, axes = {}, {}, set()
    taps, channel_first, filtered = {}, {}, {}
    kernels = {node.input[1] for node in g.node if not node.domain and node.op_type == "Conv" and len(node.input) == 2}
    factors, queries, pointwise = {}, {}, {}
    layouts, grouped, normalized = {}, {}, {}
    for w in g.initializer:
        if w.data_type != onnx.TensorProto.BFLOAT16 or w.name in refs:
            raise ValueError(f"{w.name}: expected immutable BF16 initializer")
        if row_range is None and w.name in kernels and len(w.dims) == 3 and w.dims[1] == 1:
            taps[w.name] = graph.bind(w.name, [w.dims[2], w.dims[0]],
                                      lambda tensor=w: _filter_bytes(initializer, tensor))
            continue
        if len(w.dims) == 3 and w.dims[0] == 1 and tokens:
            # ONNX split-half RoPE stores only one copy of each angle.
            tables[w.name] = graph.bind_chunks(w.name, [w.dims[1], 2*w.dims[2]],
                                                lambda tensor=w: _rotary_chunks(initializer, tensor))
        else:
            refs[w.name] = graph.bind_chunks(w.name, list(w.dims),
                                             lambda tensor=w: initializer(tensor, chunk_bytes=4 << 20))
    from axonmill.compilers.delta_scan import onnx_scans, emit
    scans = onnx_scans(g) if row_range is None else {}
    ops = {"MatMul": "matmul", "Add": "add", "Mul": "mul",
           "Relu": "relu", "Transpose": "transpose", "Softmax": "softmax"}
    for node in g.node:
        if node.output[0] in scans:
            name = node.output[0]
            if scans[name] is not None:
                refs[name] = emit(graph, refs, name, scans[name])
            continue
        name, = node.output
        if node.domain:
            if bindings is None or node.attribute or getattr(node, "overload", ""):
                raise ValueError("unsupported native ONNX call")
            refs[name] = bindings.emit(graph, name, (node.domain, node.op_type), node.input, refs)
            continue
        kind = node.op_type
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        args = list(node.input)
        if kind == "Constant" and list(attrs) == ["value"]:
            value = attrs["value"]
            if not value.dims and value.data_type == onnx.TensorProto.BFLOAT16:
                factors[name] = float(onnx.numpy_helper.to_array(value).item())
                continue
            if not value.dims and value.data_type == onnx.TensorProto.FLOAT and onnx.numpy_helper.to_array(value).item() == 1:
                pointwise[name] = ("one", None)
                continue
            if value.data_type == onnx.TensorProto.INT64 and list(value.dims) == [2]:
                layouts[name] = onnx.numpy_helper.to_array(value).tolist()
                continue
            if (value.data_type != onnx.TensorProto.INT64 or list(value.dims) != [1] or
                    onnx.numpy_helper.to_array(value).item() != 0):
                raise ValueError(f"{name}: expected batch axis zero")
            axes.add(name)
            continue
        if kind == "Reshape" and not attrs and len(args) == 2 and args[1] in layouts:
            layout = layouts[args[1]]
            if args[0] in refs and layout[0] == -1 and layout[1] > 0:
                grouped[name] = (refs[args[0]], layout[1])
            elif args[0] in normalized and layout == graph.shapes[normalized[args[0]]]:
                refs[name] = normalized[args[0]]
            else:
                raise ValueError(f"{name}: expected contiguous groups and original token layout")
            continue
        if kind == "Unsqueeze" and not attrs and args[1] in axes and args[0] in refs:
            batched[name] = refs[args[0]]
            continue
        if kind == "Squeeze" and len(args) == 2 and not attrs and args[1] in axes and args[0] in batched:
            refs[name] = batched[args[0]]
            continue
        if kind == "Transpose" and attrs == {"perm": [0, 2, 1]} and len(args) == 1:
            if args[0] in batched:
                channel_first[name] = batched[args[0]]
                continue
            if args[0] in filtered:
                batched[name] = filtered[args[0]]
                continue
        if kind == "Conv":
            if len(args) != 2 or args[0] not in channel_first or args[1] not in taps:
                raise ValueError(f"{name}: expected bias-free depthwise filter")
            data, kernel = channel_first[args[0]], taps[args[1]]
            length, channels = graph.shapes[kernel]
            if (attrs.pop("group", 1) != channels or attrs.pop("pads", None) != [length-1, 0]
                    or attrs.pop("kernel_shape", [length]) != [length] or attrs.pop("strides", [1]) != [1]
                    or attrs.pop("dilations", [1]) != [1] or attrs.pop("auto_pad", b"NOTSET") != b"NOTSET"
                    or attrs):
                raise ValueError(f"{name}: invalid causal depthwise convolution")
            filtered[name] = graph.emit(name, "causal_filter", [data, kernel])
            continue
        if kind == "RotaryEmbedding":
            span = attrs.pop("rotary_embedding_dim", 0)
            if (len(args) != 3 or args[0] not in batched or any(i not in tables for i in args[1:])
                    or set(attrs) != {"num_heads"}):
                raise ValueError(f"{name}: expected split-half rotary embedding")
            data = batched[args[0]]
            cos, sin = (tables[i] for i in args[1:])
            heads = attrs["num_heads"]
            columns = graph.shapes[data][1]
            if type(heads) is not int or heads <= 0 or columns % heads or type(span) is not int:
                raise ValueError(f"{name}: inconsistent rotary heads")
            width = columns // heads
            if (span or width) != graph.shapes[cos][1] or not 0 <= span <= width:
                raise ValueError(f"{name}: inconsistent rotary heads")
            if 0 < span < width:
                batched[name] = graph.emit(name, "partial_rotary", [data, cos, sin], width=width)
            else:
                batched[name] = graph.emit(name, "rotary", [data, cos, sin])
            continue
        if kind == "Mul" and not attrs and args[0] in batched and args[1] in factors:
            queries[name] = (batched[args[0]], factors[args[1]])
            continue
        if kind == "Attention":
            if (len(args) != 3 or any(i not in batched for i in args[1:])
                    or (args[0] not in queries and args[0] not in batched)
                    or attrs.pop("scale", None) != (1.0 if args[0] in queries else None)
                    or set(attrs) != {"q_num_heads", "kv_num_heads", "is_causal", "softmax_precision"}
                    or attrs["is_causal"] != 1 or attrs["softmax_precision"] != onnx.TensorProto.FLOAT):
                raise ValueError(f"{name}: expected unmasked causal self-attention with FP32 softmax")
            k, v = (batched[i] for i in args[1:])
            q, scale = queries.get(args[0], (batched.get(args[0]), None))
            heads, kv = attrs["q_num_heads"], attrs["kv_num_heads"]
            if heads <= 0 or kv <= 0 or graph.shapes[q][1] % heads:
                raise ValueError(f"{name}: invalid head count")
            width = graph.shapes[q][1]//heads
            if scale is not None and (width <= 0 or scale != width**-0.5):
                raise ValueError(f"{name}: inconsistent query scale")
            if graph.shapes[k][1] != width*kv:
                raise ValueError(f"{name}: inconsistent KV heads")
            arithmetic = [m.value for m in node.metadata_props if m.key == "muxrt.attention.arithmetic"]
            if arithmetic not in ([], ["bf16-steps"]):
                raise ValueError(f"{name}: invalid attention arithmetic")
            # A pre-scaled query represents the original explicit BF16 pattern.
            op = "causal_gqa" if arithmetic or scale is not None else "causal_sdpa"
            batched[name] = graph.emit(name, op, [q, k, v], width=width)
            continue
        # Collapse only a complete FP32 SiLU expression with one final
        # BF16 rounding. A sigmoid stored in BF16 has different semantics.
        if kind == "Cast" and attrs == {"to": onnx.TensorProto.FLOAT} and args[0] in refs:
            pointwise[name] = ("x", refs[args[0]])
            continue
        if any(i in pointwise for i in args):
            match kind, [pointwise.get(i) for i in args]:
                case "Neg", [("x", src)] if not attrs:
                    pointwise[name] = ("neg", src)
                case "Exp", [("neg", src)] if not attrs:
                    pointwise[name] = ("exp", src)
                case "Add", [("exp", src), ("one", None)] if not attrs:
                    pointwise[name] = ("denominator", src)
                case "Div", [("x", src), ("denominator", other)] if not attrs and src == other:
                    pointwise[name] = ("silu", src)
                case "Cast", [("silu", src)] if attrs == {"to": onnx.TensorProto.BFLOAT16}:
                    refs[name] = graph.emit(name, "silu", [src])
                case _:
                    raise ValueError(f"{name}: unsupported FP32 expression")
            continue
        if kind == "RMSNormalization":
            if (len(args) != 2 or attrs.pop("axis", -1) != -1 or attrs.pop("stash_type", 1) != 1
                    or set(attrs) - {"epsilon"} or args[1] not in refs):
                raise ValueError(f"{name}: expected last-axis RMS with FP32 accumulation")
            eps = attrs.get("epsilon", 1e-5)
            if args[0] in grouped:
                data, width = grouped[args[0]]
                if refs[args[1]] not in graph.vectors:
                    raise ValueError(f"{name}: expected a group RMS scale vector")
                normalized[name] = graph.emit(name, "rms", [data, refs[args[1]]], eps=eps, width=width)
            elif args[0] in refs:
                refs[name] = graph.emit(name, "rms", [refs[i] for i in args], eps=eps)
            else:
                raise ValueError(f"{name}: unexpected RMS layout")
            continue
        if any(i not in refs for i in args) and kind != "Gather":
            raise ValueError(f"{name}: unsupported {kind} operand or layout")
        # Exporters often share identical immutable masks across layers.
        if kind == "Identity" and not attrs:
            arg, = node.input
            refs[name] = refs[arg]
            continue
        if kind == "Gather" and tokens:
            table, indices = node.input
            if indices != x.name or attrs.pop("axis", 0) != 0 or attrs:
                raise ValueError(f"{name}: expected token Gather on axis zero")
            refs[name] = graph.embedding(name, refs[table], shape[0])
            continue
        if kind == "Gemm":
            # Torch's mm exporter writes beta=0 for absent C. Neither
            # spelling permits dropping a third operand, even with beta=0.
            transposed = attrs.pop("transB", 0)
            if (len(args) != 2 or transposed not in (0, 1) or attrs.pop("transA", 0) or
                    attrs.pop("alpha", 1) != 1 or attrs.pop("beta", 1) not in (0, 1) or attrs):
                raise ValueError(f"{name}: expected unscaled bias-free Gemm")
            refs[name] = graph.emit(name, "linear" if transposed else "matmul", [refs[i] for i in args])
            continue
        if kind not in ops:
            raise ValueError(f"{name}: unsupported ONNX operation {node.domain}.{node.op_type}")
        op = ops[node.op_type]
        if op == "softmax" and attrs.pop("axis", -1) not in (-1, 1):
            raise ValueError(f"{name}: softmax requires last axis")
        if op == "transpose" and attrs.pop("perm", [1, 0]) != [1, 0]:
            raise ValueError(f"{name}: expected transposed matrix")
        if attrs:
            raise ValueError(f"{name}: unsupported attributes {attrs}")
        refs[name] = graph.emit(name, op, [refs[i] for i in node.input])
    if y.name not in refs or graph.shapes[refs[y.name]] != output_shape:
        raise ValueError("ONNX output shape mismatch")
    return graph.finish(refs[y.name], row_range=row_range)
