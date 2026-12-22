"""Prove gated delta semantics before replacing a static, forward scan."""
from collections import Counter
import operator


def require(ok, reason):
    if not ok:
        raise ValueError(f"unsupported recurrence: {reason}")


# Both dialects reduce to the same checked dependencies. Names, independent
# instruction order and redundant casts of one operand do not affect matching.
RULES = {
    ("float", "q"): "Q", ("float", "k"): "K", ("float", "v"): "V",
    ("float", "decay"): "A", ("float", "gain"): "B",
    ("hkv,h->hkv", "state", "A"): "prior",
    ("hk,hkv->hv", "K", "prior"): "prediction",
    ("sub", "V", "prediction"): "error",
    ("hk,hv,h->hkv", "K", "error", "B"): "update",
    ("add", "prior", "update"): "next",
    ("hk,hkv->hv", "Q", "next"): "readout",
    ("bf16", "readout"): "output",
}


def prove(inputs, operations, outputs):
    require(len(inputs) == 6 and len(set(inputs)) == 6, "scan inputs")
    labels = dict(zip(inputs, ("state", "q", "k", "v", "decay", "gain")))
    for result, op, args in operations:
        label = RULES.get((op, *(labels.get(arg) for arg in args)))
        require(label and result not in labels, "scan body dependency")
        labels[result] = label
    require([labels.get(out) for out in outputs] == ["next", "output"], "scan outputs")


def validate_layout(shapes, dims, views, output):
    heads, width, values = dims
    rows = shapes[0][0]
    for matrix, view, size in zip(shapes[:3], views, (width, width, values)):
        require(view in ([-1, heads, size], [rows, heads, size])
                and matrix == [rows, heads*size], "input layout")
    require(shapes[3:] == [[rows, heads]]*2, "gate layout")
    require(output in ([-1, heads*values], [rows, heads*values]), "output layout")


def emit(graph, refs, name, match):
    args, dims, views, output = match
    require(all(x in refs for x in args), "missing input matrix")
    inputs = [refs[x] for x in args]
    validate_layout([graph.shapes[x] for x in inputs], dims, views, output)
    return graph.emit(name, "gated_delta", inputs, width=dims[1])


def torch_body(body):
    import torch

    inputs, ops, outputs = [], [], []
    for n in body.graph.nodes:
        if n.op == "placeholder":
            inputs.append(n)
        elif n.op == "output":
            outputs, = n.args
        else:
            require(n.op == "call_function" and not n.kwargs and len(n.args) == 2, "body operation")
            a, b = n.args
            if n.target == torch.ops.aten.to.dtype:
                op = {torch.float32: "float", torch.bfloat16: "bf16"}.get(b)
                ops.append((n, op, [a]))
            elif n.target == torch.ops.aten.einsum.default:
                require("->" in a, "explicit einsum result")
                ops.append((n, a.replace(" ", ""), b))
            else:
                op = {torch.ops.aten.sub.Tensor: "sub", torch.ops.aten.add.Tensor: "add"}.get(n.target)
                ops.append((n, op, [a, b]))
    prove(inputs, ops, outputs)


def torch_scans(nodes, owner=None):
    import torch

    aten = torch.ops.aten
    scans = {}

    def view(node):
        require(node.op == "call_function" and node.target in (aten.view.default, aten.reshape.default)
                and not node.kwargs and len(node.args) == 2, "matrix view")
        return list(node.args[1])

    for scan in nodes:
        if scan.op != "call_function" or str(scan.target) != "scan":
            continue
        require(scan.target is torch.ops.higher_order.scan and not scan.kwargs and len(scan.args) == 4,
                "Torch scan")
        body, initial, seq, extra = scan.args
        require(body.op == "get_attr" and len(initial) == 1 and len(seq) == 5 and not extra,
                "scan signature")
        torch_body((owner if owner is not None else scan.graph.owning_module).get_submodule(body.target))
        zero, = initial
        require(all(x.meta["val"].dtype == torch.bfloat16 for x in seq), "BF16 sequence")
        require(zero.target == aten.zeros.default and zero.kwargs.get("dtype") == torch.float32
                and not zero.kwargs.keys() - {"device", "dtype", "pin_memory"}, "zero initialization")
        dims, = zero.args
        require(len(dims) == 3 and all(type(n) is int and n > 0 for n in dims), "matrix shape")
        require(dims[1] <= 128 and dims[0]*dims[2] <= 262144, "matrix bounds")
        internal = {scan, body, zero, *seq[:3]}
        result = None
        for user in scan.users:
            require(user.target == operator.getitem and user.args[1] in (0, 1), "scan consumer")
            internal.add(user)
            if user.args[1] == 0:
                require(not user.users, "exposed final state")
            else:
                require(result is None and len(user.users) == 1, "multiple scan outputs")
                result, = user.users
        require(result is not None, "missing scan result")
        require(all(set(n.users) <= internal | {result} for n in internal), "shared internal data")
        args = [n.args[0] for n in seq[:3]] + list(seq[3:])
        scans.update(dict.fromkeys(internal))
        scans[result] = (args, dims, [view(n) for n in seq[:3]], view(result))
    return scans


def _attrs(node):
    from onnx.helper import get_attribute_value
    return {a.name: get_attribute_value(a) for a in node.attribute}


def onnx_body(body, dims):
    from onnx import TensorProto as T

    h, k, v = dims
    require(not body.initializer and not body.sparse_initializer, "nonlocal body state")
    types = [(T.FLOAT, dims), (T.BFLOAT16, [h, k]), (T.BFLOAT16, [h, k]),
             (T.BFLOAT16, [h, v]), (T.BFLOAT16, [h]), (T.BFLOAT16, [h])]
    for values, expected in ((body.input, types), (body.output, [types[0], types[3]])):
        require(len(values) == len(expected), "body signature")
        for value, (dtype, shape) in zip(values, expected):
            t = value.type.tensor_type
            require(t.elem_type == dtype and [d.dim_value for d in t.shape.dim] == shape,
                    "body tensor type or shape")
    ops = []
    for node in body.node:
        require(not node.domain and len(node.output) == 1, "body domain or output count")
        attrs = _attrs(node)
        if node.op_type == "Einsum" and set(attrs) == {"equation"}:
            op = attrs["equation"].decode("ascii").replace(" ", "")
            require("->" in op, "explicit einsum result")
        elif node.op_type == "Cast" and set(attrs) == {"to"}:
            op = {T.FLOAT: "float", T.BFLOAT16: "bf16"}.get(attrs["to"])
        else:
            require(not attrs, "body attributes")
            op = {"Add": "add", "Sub": "sub"}.get(node.op_type)
        ops.append((node.output[0], op, node.input))
    prove([x.name for x in body.input], ops, [x.name for x in body.output])


def onnx_scans(g):
    from onnx import TensorProto as T, numpy_helper

    scans = {}
    if not any(n.op_type == "Scan" and not n.domain for n in g.node):
        return scans
    producers = {x: n for n in g.node for x in n.output}
    consumers = Counter(x for n in g.node for x in n.input)
    consumers.update(x.name for x in g.output)
    flat = {n.input[0]: n for n in g.node if n.op_type == "Reshape" and not n.domain}

    def constant(name, dtype):
        node = producers.get(name)
        require(node and node.op_type == "Constant" and not node.domain and consumers[name] == 1,
                "private constant")
        tensor = _attrs(node).get("value")
        require(tensor and tensor.data_type == dtype and tensor.data_location != T.EXTERNAL,
                "inline constant type")
        scans[name] = None
        return tensor

    def view(node, rank):
        require(node and not node.domain and node.op_type == "Reshape" and len(node.input) == 2
                and not _attrs(node).get("allowzero", 0), "matrix view")
        shape = constant(node.input[1], T.INT64)
        require(list(shape.dims) == [rank], "view rank")
        return numpy_helper.to_array(shape).tolist()

    for node in g.node:
        if node.op_type != "Scan" or node.domain:
            continue
        attrs = _attrs(node)
        body = attrs.pop("body", None)
        require(body and len(node.input) == 6 and len(node.output) == 2
                and attrs.pop("num_scan_inputs", None) == 5, "scan signature")
        for side, n in (("input", 5), ("output", 1)):
            for field in ("axes", "directions"):
                require(attrs.pop(f"scan_{side}_{field}", [0]*n) == [0]*n, "scan order")
        require(not attrs, "scan attributes")
        init = producers.get(node.input[0])
        if init and init.op_type == "ConstantOfShape" and not init.domain:
            require(not init.attribute and consumers[node.input[0]] == 1, "zero initialization")
            shape = constant(init.input[0], T.INT64)
            require(list(shape.dims) == [3], "initial state rank")
            dims = numpy_helper.to_array(shape).tolist()
            scans[node.input[0]] = None
        else:
            zero = constant(node.input[0], T.FLOAT)
            dims = list(zero.dims)
            require(not numpy_helper.to_array(zero).any(), "zero initialization")
        require(len(dims) == 3 and min(dims) > 0 and dims[1] <= 128 and dims[0]*dims[2] <= 262144,
                "initial state shape")
        onnx_body(body, dims)
        carry, sequence = node.output
        require(carry and sequence, "named scan outputs")
        require(not consumers[carry] and consumers[sequence] == 1, "exposed state or shared scan")
        scans[carry] = None
        args, views = [], []
        for name in node.input[1:4]:
            require(consumers[name] == 1, "shared scan view")
            source = producers.get(name)
            views.append(view(source, 3))
            args.append(source.input[0])
            scans[name] = None
        out = flat.get(sequence)
        shape = view(out, 2)
        scans[out.output[0]] = (args+list(node.input[4:]), dims, views, shape)
    return scans
