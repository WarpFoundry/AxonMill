"""Serialize the static decoder and denoising step dialects as standard ONNX."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
import torch

if __package__:
    from . import decoder_graph
    from . import delta_scan
    from .decoder_attention import causal_gqa, causal_sdpa, rotary
else:
    import decoder_graph
    import delta_scan
    from decoder_attention import causal_gqa, causal_sdpa, rotary


DTYPES = {torch.float16: T.FLOAT16, torch.float32: T.FLOAT, torch.bfloat16: T.BFLOAT16, torch.int64: T.INT64}


def shape(node):
    return list(node.meta["val"].shape)


def info(name, node):
    return h.make_tensor_value_info(name, DTYPES[node.meta["val"].dtype], shape(node))


def _host_bytes(tensor):
    flat = tensor.contiguous().cpu().reshape(-1)
    # A one-element strided tail counts as contiguous but cannot be reinterpreted.
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    data = flat.view(torch.uint8).numpy()
    return memoryview(data).cast("B")


def external_chunks(tensor, limit=4 << 20):
    """Split before making a contiguous host copy, preserving logical C order."""
    if limit < tensor.element_size():
        raise ValueError("chunk cannot fit a single element")
    if tensor.nbytes <= limit:
        yield _host_bytes(tensor)
        return
    # A single row can itself exceed the budget, e.g. a batched matrix.
    row_bytes = tensor.nbytes // tensor.shape[0]
    if row_bytes > limit:
        for i in range(tensor.shape[0]):
            yield from external_chunks(tensor[i], limit)
        return
    rows = limit // row_bytes
    column_major = tensor.ndim == 2 and tensor.device.type == "cpu" and tensor.T.is_contiguous()
    for i in range(0, tensor.shape[0], rows):
        block = tensor[i:i+rows]
        # Recover a dense transpose from each strided column slice.
        if column_major:
            block = block.T.contiguous().T
        yield _host_bytes(block)
        del block


class Writer:
    def __init__(self, program):
        self.program = program
        self.specs = {s.arg.name: s for s in program.graph_signature.input_specs}

    def parameter(self, node, half_table=False):
        spec = self.specs[node.name]
        key = spec.target
        lifted = spec.kind.name == "CONSTANT_TENSOR" or (
            spec.kind.name == "BUFFER" and spec.persistent is False)
        source = self.program.constants if lifted else self.program.state_dict
        tensor = source.get(key)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"missing tensor binding for {node.name}")
        # Only the source tensor outlives this call. Temporary host copies can
        # reuse addresses while exporting a program loaded on an accelerator.
        alias = (tensor.device, tensor.data_ptr(), tuple(tensor.shape), tensor.stride(), tensor.dtype, half_table)
        if alias not in self.aliases:
            tensor = tensor.detach()
            if half_table:
                if tensor.ndim != 2 or not tensor.shape[1] or tensor.shape[1] % 2:
                    raise ValueError("expected duplicated split-half rotary tables")
                first, second = tensor.chunk(2, dim=-1)
                # The importer reconstructs both halves from the first.
                # Numeric equality alone silently loses the sign of zero.
                bits = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}
                kind = bits.get(tensor.dtype)
                if (kind is None or not torch.equal(first, second)
                        or not torch.equal(first.view(kind), second.view(kind))):
                    raise ValueError("expected duplicated split-half rotary tables")
                tensor = first.unsqueeze(0)
                key += ".half"
            if self.stream is None:
                param = h.make_tensor(key, DTYPES[tensor.dtype], tensor.shape, _host_bytes(tensor).tobytes(), raw=True)
            else:
                param = T(name=key, data_type=DTYPES[tensor.dtype], dims=tensor.shape,
                          data_location=T.EXTERNAL)
                param.external_data.add(key="offset", value=str(self.stream.tell()))
                param.external_data.add(key="length", value=str(tensor.nbytes))
                for data in external_chunks(tensor):
                    self.stream.write(data)
                    self.digest.update(data)
                    del data
            self.params.append(param)
            self.aliases[alias] = key
        return self.aliases[alias]

    def emit(self, op, *args, **attrs):
        name = "value_"+str(len(self.nodes))
        self.nodes.append(h.make_node(op, list(args), [name], name=name, **attrs))
        return name

    def constant(self, values, dtype=np.int64):
        return self.emit("Constant", value=onnx.numpy_helper.from_array(np.asarray(values, dtype=dtype)))

    def ref(self, node):
        if node not in self.refs:
            if node.op != "placeholder" or self.specs[node.name].kind.name not in ("BUFFER", "PARAMETER", "CONSTANT_TENSOR"):
                raise ValueError(f"unknown value {node}")
            self.refs[node] = self.parameter(node)
        return self.refs[node]

    def batch(self, x):
        return self.emit("Unsqueeze", self.ref(x), self.constant([0]))

    def scan(self, match):
        args, dims, views, output = match
        heads, width, values = dims
        if any(x.meta["val"].dtype != torch.bfloat16 for x in args):
            raise ValueError("expected BF16 scan inputs")
        delta_scan.validate_layout([shape(x) for x in args], dims, views, output)

        def bf(name, dims):
            return h.make_tensor_value_info(name, T.BFLOAT16, dims)

        def matrix(name):
            return h.make_tensor_value_info(name, T.FLOAT, dims)

        # Scope all locals to avoid shadowing a checkpoint parameter.
        prefix = f"delta_{len(self.nodes)}_"
        inputs = [matrix(prefix+"state"), bf(prefix+"q", [heads, width]),
                  bf(prefix+"k", [heads, width]), bf(prefix+"v", [heads, values]),
                  bf(prefix+"decay", [heads]), bf(prefix+"gain", [heads])]
        operations = []
        for (op, *sources), dest in delta_scan.RULES.items():
            edges = [prefix+x for x in sources]
            target = [prefix+dest]
            if op in ("float", "bf16"):
                n = h.make_node("Cast", edges, target, to=T.FLOAT if op == "float" else T.BFLOAT16)
            elif op in ("sub", "add"):
                n = h.make_node(op.title(), edges, target)
            else:
                n = h.make_node("Einsum", edges, target, equation=op)
            operations.append(n)
        body = h.make_graph(operations, prefix+"body", inputs,
                            [matrix(prefix+"next"), bf(prefix+"output", [heads, values])])
        initial = self.emit("ConstantOfShape", self.constant(dims))
        sequence = [self.emit("Reshape", self.ref(x), self.constant(view))
                    for x, view in zip(args[:3], views)]
        out = prefix+"rows"
        self.nodes.append(h.make_node("Scan", [initial, *sequence, *map(self.ref, args[3:])],
                                      [prefix+"final", out], body=body, num_scan_inputs=5))
        return self.emit("Reshape", out, self.constant(output))

    def lower(self, node):
        op, args = str(node.target), node.args
        emit, ref = self.emit, self.ref
        if node.kwargs and op not in ("aten.ones.default", "aten._assert_tensor_metadata.default"):
            raise ValueError(f"unexpected options for {node}")
        if node.target in (decoder_graph.rms, decoder_graph.group_rms):
            x, w, eps = args
            if node.target is decoder_graph.rms:
                return emit("RMSNormalization", ref(x), ref(w), epsilon=eps)
            groups = emit("Reshape", ref(x), self.constant([-1, shape(w)[0]]))
            normalized = emit("RMSNormalization", groups, ref(w), epsilon=eps)
            return emit("Reshape", normalized, self.constant(shape(x)))
        if node.target is rotary:
            x, cos, sin, *partial = args
            heads = shape(x)[1]//(partial[0] if partial else shape(cos)[1])
            options = dict(rotary_embedding_dim=shape(cos)[1]) if partial else {}
            y = emit("RotaryEmbedding", self.batch(x), self.parameter(cos, True),
                     self.parameter(sin, True), num_heads=heads, **options)
            return emit("Squeeze", y, self.constant([0]))
        if node.target in (causal_gqa, causal_sdpa):
            q, k, v, width = args[:4]
            # For widths 4**n, scale Q by an exact power of two. Letting
            # Attention split sqrt(scale) across Q and K rounds both inputs.
            query = self.batch(q)
            options = {}
            if node.target is causal_gqa and width > 0 and width & (width-1) == 0 and width.bit_length() % 2:
                factor = h.make_tensor("scale", T.BFLOAT16, [], [width**-0.5])
                query = emit("Mul", query, emit("Constant", value=factor))
                options["scale"] = 1.0
            y = emit("Attention", query, self.batch(k), self.batch(v), **options,
                     q_num_heads=shape(q)[1]//width, kv_num_heads=shape(k)[1]//width,
                     is_causal=1, softmax_precision=T.FLOAT)
            if node.target is causal_gqa:
                # Preserve intermediate rounding even when the default scale
                # cannot be expressed by an exact power-of-two query factor.
                self.nodes[-1].metadata_props.add(key="muxrt.attention.arithmetic", value="bf16-steps")
            return emit("Squeeze", y, self.constant([0]))
        match op, args:
            case "aten.embedding.default", (table, ids, *_):
                return emit("Gather", ref(table), ref(ids), axis=0)
            case "aten.linear.default", (x, weight, *bias) if len(bias) <= 1:
                return emit("Gemm", ref(x), ref(weight), *map(ref, bias), transB=1)
            case ("aten.mm.default" | "aten.matmul.default"), (x, y) if len(shape(x)) == len(shape(y)) == 2:
                return emit("MatMul", ref(x), ref(y))
            case "aten.t.default", (x,) if len(shape(x)) == 2:
                return emit("Transpose", ref(x), perm=[1, 0])
            case "aten.transpose.int", (x, a, b) if len(shape(x)) == 2 and {a % 2, b % 2} == {0, 1}:
                return emit("Transpose", ref(x), perm=[1, 0])
            case "aten.relu.default", (x,):
                return emit("Relu", ref(x))
            case "aten.softmax.int", (x, axis) if len(shape(x)) == 2 and axis in (-1, 1):
                return emit("Softmax", ref(x), axis=-1)
            case "aten.silu.default", (x,):
                # SiLU rounds once at its output, never on the sigmoid edge.
                data = ref(x)
                bf16 = x.meta["val"].dtype == torch.bfloat16
                if bf16:
                    data = emit("Cast", data, to=T.FLOAT)
                    denom = emit("Add", emit("Exp", emit("Neg", data)), self.constant(1., np.float32))
                    return emit("Cast", emit("Div", data, denom), to=T.BFLOAT16)
                return emit("Mul", data, emit("Sigmoid", data))
            case "aten.add.Tensor", (x, y):
                return emit("Add", ref(x), ref(y))
            case "aten.mul.Tensor", (x, y):
                return emit("Mul", ref(x), ref(y))
            case "aten.ones.default", ([1],) if node.kwargs.get("dtype") == torch.float32:
                return self.constant([1.], np.float32)
            case "aten._assert_tensor_metadata.default", (x,) if node.kwargs.get("dtype") == torch.float32:
                if x.meta["val"].dtype != torch.float32:
                    raise ValueError("invalid timestep dtype")
                return None
            case "aten.to.dtype", (x, torch.float32):
                return emit("Cast", ref(x), to=T.FLOAT)
            case "aten.conv2d.default", (x, w, b, *extra) if len(extra) <= 2:
                stride, pad = extra + [[1, 1], [0, 0]][len(extra):]
                return emit("Conv", ref(x), ref(w), ref(b), kernel_shape=shape(w)[2:],
                            dilations=[1, 1], group=1, strides=list(stride), pads=list(pad)*2)
            case "aten.group_norm.default", (x, groups, w, b, eps, _):
                return emit("GroupNormalization", ref(x), ref(w), ref(b), num_groups=groups, epsilon=eps)
            case "aten.unsqueeze.default", (x, axis):
                return emit("Unsqueeze", ref(x), self.constant([axis]))
            case ("aten.dropout.default", (x, _, False)) | ("aten.div.Tensor", (x, 1.)):
                return ref(x)
            case "aten.pad.default", (x, [0, 1, 0, 1], "constant", 0.):
                return emit("Pad", ref(x), self.constant([0]*6+[1, 1]))
            case "aten.flatten.using_ints", (x, 2) if len(shape(x)) == 4:
                return emit("Reshape", ref(x), self.constant([*shape(x)[:2], -1]))
            case "aten.transpose.int", (x, 1, 2) if len(shape(x)) == 3:
                return emit("Transpose", ref(x), perm=[0, 2, 1])
            case "aten.scaled_dot_product_attention.default", (q, k, v) if (
                    len(shape(q)) == 4 and shape(q)[1] == 1 and shape(q) == shape(k) == shape(v)):
                return emit("Attention", ref(q), ref(k), ref(v))
            case "aten.squeeze.dim", (x, 1) if len(shape(x)) == 4 and shape(x)[1] == 1:
                return emit("Squeeze", ref(x), self.constant([1]))
            case "aten.reshape_as.default", (x, target):
                return emit("Reshape", ref(x), emit("Shape", ref(target)))
            case "aten.contiguous.default", (x,):
                return ref(x)
            case "aten.cat.default", ([x, y], 1):
                return emit("Concat", ref(x), ref(y), axis=1)
            case "aten.upsample_nearest2d.vec", (x, None, [2., 2.]):
                return emit("Resize", ref(x), "", self.constant([1, 1, 2, 2], np.float32),
                            mode="nearest", nearest_mode="floor", coordinate_transformation_mode="asymmetric")
            case _:
                raise ValueError(f"unsupported operation {node.format_node()}")

    def save(self, path: Path, *, external=None):
        # Decide before encoding parameters. Building a giant ModelProto first
        # can exceed the protobuf limit even when saving as external data.
        self.inputs, self.params, self.nodes = [], [], []
        self.aliases, self.refs = {}, {}
        if external is None:
            external = sum(t.nbytes for source in (self.program.state_dict, self.program.constants)
                           for t in source.values() if isinstance(t, torch.Tensor)) >= 1 << 30
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp)/path.name
            self.stream = None
            if external:
                self.digest = hashlib.sha256()
                raw = Path(tmp)/"parameters.tmp"
                with raw.open("wb") as self.stream:
                    model = self._model(path)
                if self.params:
                    weights = Path(tmp)/(self.digest.hexdigest()+".data")
                    raw.rename(weights)
                    for tensor in model.graph.initializer:
                        tensor.external_data.add(key="location", value=weights.name)
            else:
                model = self._model(path)
            onnx.save(model, staged)
            onnx.checker.check_model(str(staged), full_check=True)
            if external and self.params:
                weights.replace(path.parent/weights.name)
            staged.replace(path)

    def _model(self, path):
        if [s.kind.name for s in self.program.graph_signature.output_specs] != ["USER_OUTPUT"]:
            raise ValueError("expected a single immutable output")
        graph = decoder_graph.logical_graph(self.program.graph)
        scans = delta_scan.torch_scans(graph.nodes, self.program.graph_module)
        for node in graph.nodes:
            if node in scans:
                if scans[node] is not None:
                    self.refs[node] = self.scan(scans[node])
                continue
            if node.op == "placeholder":
                if self.specs[node.name].kind.name == "USER_INPUT":
                    self.inputs.append(info(node.name, node))
                    self.refs[node] = node.name
            elif node.op == "call_function":
                self.refs[node] = self.lower(node)
            elif node.op == "output":
                result, = torch.utils._pytree.tree_leaves(node.args)
                graph = h.make_graph(self.nodes, path.stem, self.inputs,
                                     [info(self.ref(result), result)], self.params)
                model = h.make_model(graph, ir_version=11, opset_imports=[h.make_opsetid("", 23)])
                return model
            else:
                raise ValueError(f"unsupported export node {node}")
        raise ValueError("missing output")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Write a trusted static Torch export as standard ONNX")
    parser.add_argument("source", type=Path, help="trusted .pt2 export")
    parser.add_argument("output", type=Path, help="new .onnx file")
    parser.add_argument("--external-data", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    Writer(torch.export.load(args.source)).save(args.output, external=args.external_data)


if __name__ == "__main__":
    main()
