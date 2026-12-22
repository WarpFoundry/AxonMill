"""Normalize static spatial graphs for checkpoint-backed CUDA plugins."""
from dataclasses import dataclass
import math

import numpy as np
from safetensors import safe_open

# The installed plugin is also executable as a standalone directory.
if __package__:
    from .onnx_source import load_graph
    from .torch_source import nodes as torch_nodes, weight_chunks
else:
    from onnx_source import load_graph
    from torch_source import nodes as torch_nodes, weight_chunks


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Ref:
    index: int
    rank: int


@dataclass(frozen=True)
class Weight:
    name: str
    shape: tuple


@dataclass(frozen=True)
class View:
    kind: str
    source: object


def attention_view(g, op, *args):
    # Keep the head and layout transformations symbolic. Only the complete
    # sequence restoring the original query shape is a native operation.
    match op, args:
        case "flatten", (Ref(_, 4) as x,):
            return View("flatten", x)
        case "transpose", (View("flatten", x),):
            return View("sequence", x)
        case "head", (View("sequence", x),):
            return View("head", x)
        case "sdpa", (View("head", q), View("head", k), View("head", v)):
            return View("head_result", (q, k, v))
        case "squeeze", (View("head_result", qkv),):
            return View("attended", qkv)
        case "transpose", (View("attended", qkv),):
            return View("channels", qkv)
        case "restore", (View("channels", qkv), x) if x == qkv[0]:
            return g.emit("attention", *qkv)
        case _:
            raise ValueError(f"unsupported spatial attention {op}")


def expand(x, axis):
    if axis == 2:
        check((isinstance(x, Ref) and x.rank == 2) or
              (isinstance(x, Weight) and len(x.shape) == 2), "expected matrix to expand")
        return View("axis2", x)
    check(axis == 3 and isinstance(x, View) and x.kind == "axis2", "unsupported unsqueeze")
    return View("spatial", x.source)


def checkpoint_file(path):
    # pread avoids retaining mapped pages for the lifetime of the whole graph.
    try:
        return safe_open(path, framework="np", backend="pread")
    except TypeError as error:  # Older safetensors releases only support mmap.
        if "backend" not in str(error):
            raise
        return safe_open(path, framework="np")


class SpatialGraph:
    def __init__(self, reader):
        self.reader = reader
        self.params = {k for k in reader.keys() if k.startswith(self.prefixes)}
        self.used = set()
        self.nodes = [{"op": name} for name in self.shapes]
        self.cache = {}

    def weight(self, key, shape, chunks):
        name = key.removeprefix("model.")
        reason = f"checkpoint mismatch for {name}"
        check(name in self.params and shape and min(shape) > 0, reason)
        ref = self.reader.get_slice(name)
        check(tuple(ref.get_shape()) == shape and ref.get_dtype() == ("F16" if self.dtype == np.float16 else "F32"),
              reason)
        row_bytes = math.prod(shape[1:]) * np.dtype(self.dtype).itemsize
        rows = max(1, (4 << 20)//row_bytes)
        ranges = range(0, shape[0], rows)
        for i, block in zip(ranges, chunks(rows, rows*row_bytes), strict=True):
            expected = ref[i:min(i+rows, shape[0])].view(np.uint8).reshape(-1)
            check(np.array_equal(expected, np.frombuffer(block, dtype=np.uint8)), reason)
        return Weight(name, shape)

    def alias(self, key, source):
        ref = self.reader.get_slice(source.name)
        return self.weight(key, source.shape, lambda rows, _: (
            ref[i:min(i+rows, source.shape[0])] for i in range(0, source.shape[0], rows)))

    def emit(self, op, *args, **fields):
        check(all(isinstance(i, Ref) for i in args), f"invalid {op} edge")
        rank = args[0].rank
        expected = [4, 2] if op == "bias" else [rank if op in ("project", "silu") else 4]*len(args)
        check([x.rank for x in args] == expected, f"wrong rank for {op}")
        args = tuple(x.index for x in args)
        key = op, args, tuple(fields.items())
        if key not in self.cache:
            self.cache[key] = len(self.nodes)
            self.nodes.append(dict(op=op, inputs=args, **fields))
        return Ref(self.cache[key], rank)

    def pair(self, w, b):
        check(isinstance(w, Weight) and isinstance(b, Weight) and w.name.endswith(".weight")
              and b.name == w.name[:-6]+"bias" and b.shape == w.shape[:1], "unpaired parameters")
        self.used.update((w.name, b.name))
        return w.name[:-7]

    def project(self, x, w, b, stride=None, pads=None, kernel_shape=None):
        source = x.source if isinstance(x, View) else x
        check(isinstance(source, Ref) and source.rank == (2 if stride is None else 4),
              "wrong projection input rank")
        if stride is None:
            check(isinstance(w, Weight) and len(w.shape) == 2, "expected linear weight")
            kernel, step = 0, 1
        else:
            if isinstance(w, View):
                check(w.kind == "spatial" and isinstance(w.source, Weight)
                      and len(w.source.shape) == 2, "bad pointwise projection")
                w, kernel = w.source, 0
            else:
                check(isinstance(w, Weight) and w.shape[2:] in ((1, 1), (3, 3)), "bad convolution")
                kernel = w.shape[2]
            check(kernel_shape is None or kernel_shape == [kernel or 1]*2, "bad kernel shape")
            if isinstance(x, View):
                check(x.kind == "pad" and kernel == 3 and stride == [2, 2] and pads == [0]*4,
                      "bad downsample")
                x, step = x.source, 2
            else:
                check(stride == [1, 1] and pads == [kernel//2]*4, "unsupported stride or padding")
                step = 1
        return self.emit("project", x, name=self.pair(w, b), channels=w.shape[0],
                         kernel=kernel, stride=step, activate=False)

    def norm(self, x, w, b):
        return self.emit("norm", x, name=self.pair(w, b), activate=False)

    def add(self, x, y):
        if isinstance(y, View) and y.kind == "spatial":
            return self.emit("bias", x, y.source)
        return self.emit("add", x, y)


def from_torch(path, g):
    import torch
    values = {}
    for n, target, tensor in torch_nodes(path):
        if n.op == "placeholder":
            dtype = torch.float16 if g.dtype == np.float16 else torch.float32
            if target is not None:
                check(tensor.dtype == dtype, "bad spatial weight")
                values[n] = g.weight(target, tuple(tensor.shape), lambda _, limit: weight_chunks(tensor, limit))
            else:
                check(tensor.dtype == dtype and tuple(tensor.shape) == g.shapes.get(n.name),
                      "bad graph input")
                values[n] = Ref(list(g.shapes).index(n.name), tensor.ndim)
            continue
        args = torch.fx.map_arg(n.args, values.__getitem__)
        if n.op == "output":
            out, = torch.utils._pytree.tree_leaves(args)
            return g.finish(out)
        op = str(n.target)
        check(n.op == "call_function" and (not n.kwargs or op in
              ("aten.ones.default", "aten._assert_tensor_metadata.default")), f"unsupported {n}")
        match op, args:
            case "aten.ones.default", ([1],) if n.kwargs.get("dtype") == torch.float32:
                value = "one"
            case "aten.mul.Tensor", (Ref(1, 2), "one"):
                value = Ref(1, 2)
            case "aten._assert_tensor_metadata.default", (Ref(1, 2), *meta):
                # Re-export may move the static dtype out of keyword arguments.
                dtype = n.kwargs.get("dtype") if not meta else meta[-1]
                check((not meta or (meta == [None, None, torch.float32] and "dtype" not in n.kwargs))
                      and dtype == torch.float32 and g.dtype == np.float32
                      and set(n.kwargs) <= {"dtype", "device", "layout"}
                      and n.kwargs.get("layout", torch.strided) == torch.strided
                      and not n.users, "unsupported tensor metadata assertion")
                value = None
            case "aten.to.dtype", (Ref(1, 2), torch.float32):
                value = Ref(1, 2)
            case "aten.linear.default", (x, w, b):
                value = g.project(x, w, b)
            case "aten.conv2d.default", (x, w, b, *extra) if len(extra) <= 2:
                stride, pad = extra + [[1, 1], [0, 0]][len(extra):]
                value = g.project(x, w, b, list(stride), list(pad)*2)
            case "aten.group_norm.default", (x, 32, w, b, 1e-6, False):
                value = g.norm(x, w, b)
            case "aten.silu.default", (x,):
                value = g.emit("silu", x)
            case "aten.flatten.using_ints", (x, 2):
                value = attention_view(g, "flatten", x)
            case "aten.transpose.int", (x, 1, 2):
                value = attention_view(g, "transpose", x)
            case "aten.unsqueeze.default", (x, 1):
                value = attention_view(g, "head", x)
            case "aten.scaled_dot_product_attention.default", (q, k, v):
                value = attention_view(g, "sdpa", q, k, v)
            case "aten.squeeze.dim", (x, 1):
                value = attention_view(g, "squeeze", x)
            case "aten.reshape_as.default", (x, target):
                value = attention_view(g, "restore", x, target)
            case "aten.contiguous.default", (Ref(_, 4) as x,):
                value = x
            case "aten.unsqueeze.default", (x, axis):
                value = expand(x, axis)
            case "aten.add.Tensor", (x, y):
                value = g.add(x, y)
            case ("aten.dropout.default", (x, 0., False)) | ("aten.div.Tensor", (x, 1.)):
                value = x
            case "aten.pad.default", (x, [0, 1, 0, 1], "constant", 0.):
                value = View("pad", x)
            case "aten.cat.default", ([x, y], 1):
                value = g.emit("concat", x, y)
            case "aten.upsample_nearest2d.vec", (x, None, [2., 2.]):
                value = g.emit("nearest", x)
            case _:
                raise ValueError(f"unsupported {n.format_node()}")
        values[n] = value
    raise ValueError("missing noise output")


def from_onnx(path, g):
    from onnx import helper, numpy_helper
    graph, initializer = load_graph(path)
    values = {"": None}
    dtype = helper.np_dtype_to_tensor_dtype(np.dtype(g.dtype))
    check([x.name for x in graph.input] == list(g.shapes), "unexpected spatial inputs")
    for i, x in enumerate(graph.input):
        t = x.type.tensor_type
        check(t.elem_type == dtype and tuple(d.dim_value for d in t.shape.dim) == g.shapes[x.name],
              "bad spatial input")
        values[x.name] = Ref(i, len(t.shape.dim))
    for item in graph.initializer:
        check(item.data_type == dtype, f"checkpoint mismatch for {item.name}")
        values[item.name] = g.weight(item.name, tuple(item.dims),
                                     lambda _, limit: initializer(item, chunk_bytes=limit))
    for n in graph.node:
        name, = n.output
        args = [values[x] for x in n.input]
        a = {i.name: helper.get_attribute_value(i) for i in n.attribute}
        op = n.op_type
        match op, args:
            case "Identity", [Weight() as w] if not a:
                value = g.alias(name, w)
            case "Constant", [] if list(a) == ["value"]:
                data = numpy_helper.to_array(a["value"])
                check(data.size <= 8 and data.dtype in (np.int64, np.float32), "bad constant")
                value = View("constant", data.tolist())
            case "Mul", [Ref(1, 2), View("constant", [1.])] if not a:
                value = Ref(1, 2)
            case "Cast", [Ref(1, 2)] if a == {"to": 1}:
                value = Ref(1, 2)
            case "Div", [x, View("constant", 1.)] if not a:
                value = x
            case "Gemm", [x, w, b] if {"alpha": 1., "beta": 1., **a} == {"alpha": 1., "beta": 1., "transB": 1}:
                value = g.project(x, w, b)
            case "Conv", [x, w, b]:
                stride, pads, kernel = a.pop("strides"), a.pop("pads"), a.pop("kernel_shape")
                check(a == {"dilations": [1, 1], "group": 1}, "bad Conv attributes")
                value = g.project(x, w, b, stride, pads, kernel)
            case "GroupNormalization", [x, w, b] if a == {
                "num_groups": 32, "epsilon": float(np.float32(1e-6))
            }:
                value = g.norm(x, w, b)
            case "Sigmoid", [Ref() as x] if not a:
                value = View("sigmoid", x)
            case "Mul", [x, View("sigmoid", src)] if not a and src == x:
                value = g.emit("silu", x)
            case "Reshape", [Ref(_, 4) as x, View("constant", [1, width, -1])] if not a and width == g.attention_width:
                value = attention_view(g, "flatten", x)
            case "Transpose", [x] if a == {"perm": [0, 2, 1]}:
                value = attention_view(g, "transpose", x)
            case "Unsqueeze", [x, View("constant", [1])] if not a:
                value = attention_view(g, "head", x)
            case "Attention", [q, k, v] if not a:
                value = attention_view(g, "sdpa", q, k, v)
            case "Squeeze", [x, View("constant", [1])] if not a:
                value = attention_view(g, "squeeze", x)
            case "Attention", [View("sequence", q), View("sequence", k), View("sequence", v)] if a == {
                "q_num_heads": 1, "kv_num_heads": 1
            }:
                value = View("attended", (q, k, v))
            case "Shape", [Ref(_, 4) as x] if not a:
                value = View("shape", x)
            case "Reshape", [data, View("shape", x)] if not a:
                value = attention_view(g, "restore", data, x)
            case "Unsqueeze", [x, View("constant", [axis])] if not a:
                value = expand(x, axis)
            case "Add", [x, y] if not a:
                value = g.add(x, y)
            case "Pad", [x, View("constant", [0, 0, 0, 0, 0, 0, 1, 1])] if not a:
                value = View("pad", x)
            case "Concat", [x, y] if a == {"axis": 1}:
                value = g.emit("concat", x, y)
            case "Resize", [x, None, View("constant", [1., 1., 2., 2.])] if a == {
                "coordinate_transformation_mode": b"asymmetric", "mode": b"nearest", "nearest_mode": b"floor"
            }:
                value = g.emit("nearest", x)
            case _:
                raise ValueError(f"unsupported ONNX node {n.name} ({op})")
        values[name] = value
    output, = graph.output
    t = output.type.tensor_type
    check(t.elem_type == dtype and tuple(d.dim_value for d in t.shape.dim) == g.output_shape,
          "unexpected spatial output")
    return g.finish(values[output.name])


def import_spatial(source, checkpoint, graph_type):
    frontend = {".onnx": from_onnx, ".pt2": from_torch}.get(source.suffix)
    check(frontend is not None, "expected .pt2 or .onnx")
    with checkpoint_file(checkpoint/graph_type.weights) as reader:
        return frontend(source, graph_type(reader))
