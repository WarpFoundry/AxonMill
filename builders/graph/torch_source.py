"""Read a trusted torch.export graph without installing Python operator kernels."""


def weight_chunks(tensor, limit=4 << 20):
    """Slice on the source device before copying or changing the layout."""
    import torch

    tensor = tensor.detach()
    row_bytes = tensor.nbytes // tensor.shape[0]
    if limit < row_bytes:
        raise ValueError("weight chunk must fit one row")
    rows = limit // row_bytes
    column_major = tensor.ndim == 2 and tensor.device.type == "cpu" and tensor.T.is_contiguous()
    for start in range(0, tensor.shape[0], rows):
        block = tensor[start:start+rows]
        # Pack the adjacent columns first so the CPU transpose sees a
        # dense matrix instead of one strided load per output element.
        if column_major:
            block = block.T.contiguous().T
        flat = block.cpu().contiguous().reshape(-1)
        del block
        # A singleton may still have a non-unit stride after contiguous().
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        yield memoryview(flat.view(torch.uint8).numpy()).cast("B")
        del flat


def nodes(path, *, row_range=None, scans=None):
    """Read standard Torch exports without installing process-wide operator schemas."""
    import torch

    try:
        program = torch.export.load(path)
    except RuntimeError as exc:
        raise ValueError(f"cannot load Torch export: {exc} For legacy custom operators, "
                         "migrate to standard ATen operations before import") from exc
    if scans is not None and row_range is None:
        from axonmill.compilers.delta_scan import torch_scans
        scans.update(torch_scans(program.graph.nodes, program.graph_module))
    signature = program.graph_signature
    if [spec.kind.name for spec in signature.output_specs] != ["USER_OUTPUT"]:
        raise ValueError("expected one immutable output")
    inputs = {spec.arg.name: spec for spec in signature.input_specs}
    if row_range is not None:
        # Do not specialize an expression (for example 2*s) as a free row count.
        data, = [node for node in program.graph.nodes if node.op == "placeholder"
                 and inputs[node.name].kind.name == "USER_INPUT"]
        output, = [node for node in program.graph.nodes if node.op == "output"]
        result, = torch.utils._pytree.tree_leaves(output.args)
        x, y = data.meta["val"], result.meta["val"]
        if (x.ndim != 2 or y.ndim != 2 or not isinstance(x.shape[0], torch.SymInt)
                or not isinstance(y.shape[0], torch.SymInt)
                or type(x.shape[1]) is not int or type(y.shape[1]) is not int
                or x.shape[0].node.expr != y.shape[0].node.expr):
            raise ValueError("expected one shared symbolic row dimension")
        symbol = x.shape[0].node.expr
        bounds = program.range_constraints.get(symbol)
        if (not symbol.is_Symbol or bounds is None or row_range[0] < bounds.lower
                or row_range[1] > bounds.upper):
            raise ValueError("requested row range exceeds Torch export constraints")
    for node in program.graph.nodes:
        if node.op != "placeholder":
            yield node, None, None
            continue
        spec = inputs[node.name]
        if spec.kind.name == "USER_INPUT":
            value = node.meta.get("val")
            target = None
        elif spec.kind.name in ("BUFFER", "PARAMETER", "CONSTANT_TENSOR"):
            target = spec.target
            lifted = spec.kind.name == "CONSTANT_TENSOR" or (
                spec.kind.name == "BUFFER" and spec.persistent is False)
            value = (program.constants if lifted else program.state_dict).get(target)
        else:
            raise ValueError(f"{node.name}: unsupported Torch input")
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{node.name}: expected a tensor binding")
        yield node, target, value


def _torch_norm(start, pending):
    """Recognize the BF16 rounding boundary before the learned scale."""
    import torch

    def only(node, target, kwargs=None):
        if len(node.users) == 1:
            user, = node.users
            if str(user.target) == target and user.kwargs == (kwargs or {}):
                return user
        raise ValueError(f"{node.name}: expected one RMS consumer {target}")

    grouped = str(start.target) == "aten.reshape.default"
    cast = torch.ops.aten._to_copy.default
    norm = start
    if grouped:
        if start.kwargs or len(start.users) != 1:
            raise ValueError("expected private RMS reshape")
        norm, = start.users
    if norm.target == cast:
        # The input cast feeds exactly the square and the normalization.
        # All other intermediates must be private to this reduction.
        if (len(norm.args) != 1 or norm.kwargs != {"dtype": torch.float32}
                or len(norm.users) != 2):
            raise ValueError("expected explicit RMS input cast")
        data, = norm.args
        square = next((n for n in norm.users if n.target == torch.ops.aten.pow.Tensor_Scalar), None)
        if square is None or square.args != (norm, 2) or square.kwargs:
            raise ValueError("expected RMS square")
        mean = only(square, "aten.mean.dim")
        add = only(mean, "aten.add.Tensor")
        inv = only(add, "aten.rsqrt.default")
        unit = only(inv, "aten.mul.Tensor")
        end = only(unit, "aten._to_copy.default", {"dtype": torch.bfloat16})
        if (mean.args != (square, [-1], True) or len(add.args) != 2 or add.args[0] is not mean
                or inv.args != (add,) or unit.args != (norm, inv) or end.args != (unit,)):
            raise ValueError("invalid explicit RMS reduction")
        for node in (norm, square, mean, add, inv, unit, end):
            if node is not start:
                pending[node] = None
        norm, dims, scale, eps = end, [data.meta["val"].shape[-1]], None, add.args[1]
    else:
        if norm.target != torch.ops.aten.rms_norm.default or norm.kwargs or len(norm.args) != 4:
            raise ValueError(f"{start.name}: expected explicit unweighted RMSNorm")
        data, dims, scale, eps = norm.args
    if (scale is not None or type(eps) is not float or len(dims) != 1
            or type(dims[0]) is not int or dims[0] <= 0):
        raise ValueError(f"{norm.name}: expected unweighted RMSNorm over the last dimension")
    mul = only(norm, "aten.mul.Tensor")
    if len(mul.args) != 2 or mul.args[1] is not norm:
        raise ValueError(f"{norm.name}: expected scale times normalized rows")
    if grouped:
        end = only(mul, "aten.reshape_as.default")
        if (len(start.args) != 2 or start.args[1] != [-1, dims[0]] or data is not start
                or end.args != (mul, start.args[0])):
            raise ValueError(f"{start.name}: invalid grouped RMS reshape")
        pending[norm] = pending[mul] = None
        data = start.args[0]
    else:
        end = mul
    pending[end] = data, mul.args[0], dims[0], eps, grouped


def _filter_end(start, data, taps, graph):
    """Match [T,C] -> [C,T] -> padded depthwise convolution -> crop -> [T,C]."""
    def swap(node):
        if node.op != "call_function" or node.kwargs:
            return False
        if str(node.target) in ("aten.numpy_T.default", "aten.t.default"):
            return len(node.args) == 1
        return (str(node.target) == "aten.transpose.int" and len(node.args) == 3
                and all(type(i) is int and -2 <= i < 2 for i in node.args[1:])
                and node.args[1] % 2 != node.args[2] % 2)

    if not swap(start) or len(start.users) != 1:
        return None
    conv, = start.users
    if str(conv.target) != "aten.conv1d.default":
        return None
    rows, channels = graph.shapes[data]
    kernel = taps.get(conv.args[1])
    if kernel is None or conv.kwargs or len(conv.users) != 1:
        raise ValueError("expected one cropped depthwise convolution")
    length, width = graph.shapes[kernel]
    if width != channels or conv.args != (start, conv.args[1], None, [1], [length-1], [1], channels):
        raise ValueError("invalid causal depthwise convolution")
    crop, = conv.users
    if (str(crop.target) != "aten.slice.Tensor" or crop.kwargs or len(crop.users) != 1
            or crop.args not in ((conv, 1, 0, rows), (conv, 1, 0, rows, 1))):
        raise ValueError("expected causal prefix crop")
    end, = crop.users
    if not swap(end):
        raise ValueError("expected token-major filter result")
    return conv, crop, end, kernel


def torch_graph(path, *, row_range=None, bindings=None):
    import torch

    from .ir import OPERANDS, SourceGraph, validate_row_range
    from .torch_attention import CausalAttention, collect_heads, lower as lower_attention, lower_sdpa

    validate_row_range(row_range)
    graph, refs = SourceGraph(), {}
    pending = {}
    taps, filters = {}, {}
    heads = {}
    tokens = None
    weights = {}
    ops = {"aten.linear.default": "linear", "aten.silu.default": "silu",
           "aten.mm.default": "matmul", "aten.matmul.default": "matmul",
           "aten.add.Tensor": "add", "aten.mul.Tensor": "mul",
           "aten.relu.default": "relu", "aten.softmax.int": "softmax",
           "aten.transpose.int": "transpose", "aten.t.default": "transpose"}
    if bindings is not None:
        bindings.declare_torch(torch)
    from axonmill.compilers.delta_scan import emit
    scans = {}
    for n, target, value in nodes(path, row_range=row_range, scans=scans):
        if n in scans:
            if scans[n] is not None:
                refs[n] = emit(graph, refs, n.name, scans[n])
            continue
        if n.op == "output":
            result, = torch.utils._pytree.tree_leaves(n.args)
            return graph.finish(refs[result], row_range=row_range)
        if n.op == "placeholder":
            if target is None:
                if value.dtype in (torch.int32, torch.int64) and value.ndim == 1:
                    if tokens is not None or graph.nodes:
                        raise ValueError("expected one token vector")
                    tokens = n
                    continue
                if tokens is not None:
                    raise ValueError("expected one token vector")
                if value.dtype != torch.bfloat16:
                    raise ValueError(f"{n.name}: expected BF16 input")
                refs[n] = graph.input(n.name, [row_range[1], value.shape[1]] if row_range else list(value.shape))
                continue
            if value.dtype != torch.bfloat16:
                raise ValueError(f"{n.name}: expected BF16 weight")
            if row_range is None and value.ndim == 3 and value.shape[1] == 1:
                taps[n] = graph.bind_chunks(target, [value.shape[2], value.shape[0]],
                                            lambda t=value: weight_chunks(t[:, 0, :].T))
                continue
            alias = (value.device, value.data_ptr(), tuple(value.shape), value.stride())
            if alias not in weights:
                weights[alias] = graph.bind_chunks(target, list(value.shape),
                                                   lambda tensor=value: weight_chunks(tensor))
            refs[n] = weights[alias]
        elif n in filters:
            if filters[n] is not None:
                refs[n] = graph.emit(n.name, "causal_filter", filters[n])
        elif (taps and n.op == "call_function" and n.args and isinstance(n.args[0], torch.fx.Node)
              and n.args[0] in refs and (match := _filter_end(n, refs[n.args[0]], taps, graph))):
            conv, crop, end, kernel = match
            filters[conv] = filters[crop] = None
            filters[end] = [refs[n.args[0]], kernel]
        elif bindings is not None and n.op == "call_function" and str(n.target) in bindings.rules:
            if n.kwargs:
                raise ValueError("expected positional native inputs")
            values = [getattr(arg, "meta", {}).get("val") for arg in (*n.args, n)]
            if any(not isinstance(v, torch.Tensor) or v.dtype != torch.bfloat16 or v.ndim != 2
                   for v in values):
                raise ValueError("native Torch calls require BF16 matrices")
            def dimensions(v):
                return tuple(d.node.expr if isinstance(d, torch.SymInt) else d for d in v.shape)
            if any(dimensions(v) != dimensions(values[0]) for v in values[1:]):
                raise ValueError("native Torch shape mismatch")
            refs[n] = bindings.emit(graph, n.name, str(n.target), n.args, refs)
        elif n in pending:
            binding = pending.pop(n)
            if binding is None:
                continue
            if isinstance(binding, CausalAttention):
                refs[n] = graph.emit(n.name, "causal_sdpa", binding.args, width=binding.width)
                continue
            data, scale, width, eps, grouped = binding
            x, w = refs.get(data), refs.get(scale)
            if (x is None or w not in graph.vectors or graph.shapes[w] != [1, width]
                    or (not grouped and graph.shapes[x][1] != width)):
                raise ValueError(f"{n.name}: invalid RMS scale or width")
            attrs = {"width": width} if grouped else {}
            refs[n] = graph.emit(n.name, "rms", [x, w], eps=eps, **attrs)
        elif n.op == "call_function" and str(n.target) == "aten.view.default":
            if not collect_heads(n, graph, refs, pending, heads):
                lower_attention(n, graph, refs, pending)
        elif n.op == "call_function" and n.target == torch.ops.aten.scaled_dot_product_attention.default:
            lower_sdpa(n, graph, refs, pending, heads)
        elif n.op == "call_function" and str(n.target) in ("aten.rms_norm.default", "aten.reshape.default", "aten._to_copy.default"):
            _torch_norm(n, pending)
        elif n.op == "call_function" and str(n.target) == "aten.embedding.default":
            if (tokens is None or n.args[1] is not tokens or n.kwargs or
                    (len(n.args) > 2 and type(n.args[2]) is not int) or
                    tuple(n.args[3:]) not in ((), (False,), (False, False))):
                raise ValueError(f"{n.name}: expected plain token embedding")
            refs[n] = graph.embedding(n.name, refs[n.args[0]], tokens.meta["val"].shape[0])
        elif n.op == "call_function" and str(n.target) in ops:
            op = ops[str(n.target)]
            count = OPERANDS[op]
            args, extra = n.args[:count], n.args[count:]
            if n.kwargs or len(args) != count or any(x not in refs for x in args):
                raise ValueError(f"{n.name}: expected matrix operands without keyword arguments")
            if op == "softmax":
                if extra not in ((1,), (-1,)):
                    raise ValueError(f"{n.name}: expected last-axis softmax")
            elif str(n.target) == "aten.transpose.int":
                if (len(extra) != 2 or any(type(d) is not int or not -2 <= d < 2 for d in extra)
                        or extra[0] % 2 == extra[1] % 2):
                    raise ValueError(f"{n.name}: expected transposed matrix")
            elif extra:
                raise ValueError(f"{n.name}: unsupported {op} attributes or bias")
            refs[n] = graph.emit(n.name, op, [refs[x] for x in args])
        else:
            raise ValueError(f"{n.name}: unsupported Torch operation {n.target}")
    raise ValueError("missing Torch output")
