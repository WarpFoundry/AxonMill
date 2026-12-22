"""Lower a captured single-sequence forward to a stateless token graph."""
import math
import torch
from torch import fx

if __package__:
    from .decoder_graph import rms, group_rms
    from .decoder_attention import causal_gqa, causal_sdpa, rotary
else:
    from decoder_graph import rms, group_rms
    from decoder_attention import causal_gqa, causal_sdpa, rotary

aten = torch.ops.aten


def require(condition, message):
    if not condition:
        raise ValueError(message)


def args(node, target, count):
    require(isinstance(node, fx.Node) and node.target == target and len(node.args) == count
            and not node.kwargs, f"expected {target} at {node}")
    return node.args


def shape(node):
    return tuple(node.meta["val"].shape)


def static_values(program):
    """Evaluate only deterministic, token-independent position and mask expressions."""
    values = {}
    inputs = {s.arg.name: s for s in program.graph_signature.input_specs}
    for node in program.graph.nodes:
        if node.op == "placeholder":
            spec = inputs[node.name]
            if spec.kind.name == "BUFFER":
                values[node] = (program.state_dict if spec.persistent else program.constants)[spec.target]
            elif spec.kind.name == "CONSTANT_TENSOR":
                values[node] = program.constants[spec.target]
        elif (node.op == "call_function" and node.target in (aten.detach_.default, aten.detach.default)
              and len(node.args) == 1 and not node.kwargs and node.args[0] in values):
            # Some exporters lift the mask fill scalar and detach its copy.
            # Never change the original constant's autograd metadata.
            values[node] = values[node.args[0]].detach()
        elif (node.op == "call_function" and node.target == aten.copy_.default
              and node.args[0] in values):
            # Multi-axis tables may assign strided slices through aliases.
            # For shared positions only a byte-identical write is redundant.
            # Never write into checkpoint storage, or ignore a dynamic update.
            dst, src = args(node, aten.copy_.default, 2)
            require(src in values, "dynamic write to static tensor")
            left, right = values[dst], values[src]
            require(left.shape == right.shape and left.dtype == right.dtype and
                    torch.equal(left.flatten().clone(memory_format=torch.contiguous_format).view(torch.uint8),
                                right.flatten().clone(memory_format=torch.contiguous_format).view(torch.uint8)),
                    "non-identical write to static tensor")
            values[node] = left
        elif (node.op == "call_function" and all(i in values for i in node.all_input_nodes)
              and node.target in (
                  aten.lift_fresh_copy.default, aten.arange.default, aten.add.Tensor, aten.sub.Tensor, aten.unsqueeze.default,
                  aten.alias.default, aten.view.default, aten.select.int, aten.slice.Tensor, aten.diff.default, aten.ne.Scalar, aten.cumsum.default,
                  aten.expand.default, aten.new_ones.default, aten.index.Tensor, aten.le.Tensor,
                  aten.eq.Tensor, aten.to.dtype_layout, aten.to.dtype, aten.to.device,
                  aten.__and__.Tensor, aten.zeros.default, aten.where.ScalarOther, aten.mul.Tensor,
                  aten.cat.default, aten.cos.default, aten.sin.default)):
            values[node] = node.target(*fx.map_arg(node.args, values.__getitem__),
                                       **fx.map_arg(node.kwargs, values.__getitem__))
    return values


def normalize(node):
    weight, cast = args(node, aten.mul.Tensor, 2)
    scaled, dtype = args(cast, aten.to.dtype, 2)
    data, reciprocal = args(scaled, aten.mul.Tensor, 2)
    variance, = args(reciprocal, aten.rsqrt.default, 1)
    mean, eps = args(variance, aten.add.Tensor, 2)
    square, axes, keep = args(mean, aten.mean.dim, 3)
    value, exponent = args(square, aten.pow.Tensor_Scalar, 2)
    x, compute = args(data, aten.to.dtype, 2)
    require(value is data and compute == torch.float32 and dtype == torch.bfloat16
            and exponent == 2 and axes == [-1] and keep and math.isfinite(eps) and eps > 0
            and shape(weight) == (shape(x)[-1],), "unsupported normalization")
    return x, weight, eps


def heads(node, rows, width):
    x, i, j = args(node, aten.transpose.int, 3)
    require((i, j) == (1, 2), "invalid head permutation")
    norm = None
    if x.target == aten.mul.Tensor:
        x, weight, eps = normalize(x)
        norm = weight, eps
    src, _ = args(x, aten.view.default, 2)
    require(shape(src)[:2] == (1, rows) and len(shape(src)) == 3 and
            shape(x) == (1, rows, shape(src)[2]//width, width), "invalid head view")
    return src, norm


def rotate_inputs(node, width):
    source = None
    if node.target == aten.cat.default:
        parts, dim = args(node, aten.cat.default, 2)
        require(dim == -1 and len(parts) == 2, "invalid rotary suffix")
        node, tail = parts
        source, axis, span, stop = args(tail, aten.slice.Tensor, 4)
        require(axis == 3 and stop == 2**63-1 and type(span) is int and
                0 < span < width and shape(source)[-1] == width, "invalid rotary span")
        width = span
    direct, cross = args(node, aten.add.Tensor, 2)
    x, cos = args(direct, aten.mul.Tensor, 2)
    pair, sin = args(cross, aten.mul.Tensor, 2)
    parts, axis = args(pair, aten.cat.default, 2)
    neg, lo = parts
    hi, = args(neg, aten.neg.default, 1)
    require(axis == -1 and width % 2 == 0
            and args(lo, aten.slice.Tensor, 4) == (x, 3, 0, width//2)
            and args(hi, aten.slice.Tensor, 4) == (x, 3, width//2, 2**63-1),
            "expected split-half rotary")
    if source is not None:
        require(args(x, aten.slice.Tensor, 4) == (source, 3, 0, width),
                "rotary prefix and suffix must partition one head")
        x = source
    require(shape(cos)[-1] == shape(sin)[-1] == width, "invalid rotary table width")
    return x, cos, sin


def unrepeat(node, rows, width, count):
    if node.target != aten.reshape.default:
        return node
    expanded, _ = args(node, aten.reshape.default, 2)
    view, _ = args(expanded, aten.expand.default, 2)
    original, axis = args(view, aten.unsqueeze.default, 2)
    groups = shape(original)[1]
    require(axis == 2 and count % groups == 0 and
            shape(expanded) == (1, groups, count//groups, rows, width)
            and shape(node) == (1, count, rows, width), "invalid repeated heads")
    return original


def attention(node, rows):
    packed, _ = args(node, aten.reshape.default, 2)
    transposed = packed
    if packed.target == aten.contiguous.default:
        transposed, = args(packed, aten.contiguous.default, 1)
    product, i, j = args(transposed, aten.transpose.int, 3)
    if product.target == aten.reshape.default:
        source, _ = args(product, aten.reshape.default, 2)
        require(shape(source) == shape(product), "unexpected attention reshape")
        product = source
    sdpa = product.target == aten.scaled_dot_product_attention.default
    grouped = False
    if sdpa:
        q, key, value = product.args[:3]
        _, count, _, width = shape(q)
        grouped = product.kwargs.get("enable_gqa", False)
        require(not set(product.kwargs) - {"scale", "enable_gqa"} and type(grouped) is bool
                and product.kwargs.get("scale", width**-0.5) == width**-0.5,
                "unsupported SDPA attributes")
        tail = product.args[3:]
        require(tail == (None, 0., True) or (len(tail) == 1 and isinstance(tail[0], fx.Node)),
                "expected causal SDPA without dropout")
        mask = tail[0]
    else:
        probs, value = args(product, aten.matmul.default, 2)
        cast, rate, training = args(probs, aten.dropout.default, 3)
        softmax, dtype = args(cast, aten.to.dtype, 2)
        total, axis, compute = args(softmax, aten.softmax.int, 3)
        scaled, mask = args(total, aten.add.Tensor, 2)
        dot, scale = args(scaled, aten.mul.Tensor, 2)
        q, kt = args(dot, aten.matmul.default, 2)
        key, a, b = args(kt, aten.transpose.int, 3)
        _, count, _, width = shape(q)
        require((a, b) == (2, 3) and rate == 0 and not training and axis == -1
                and dtype == torch.bfloat16 and compute == torch.float32 and scale == width**-0.5,
                "unsupported attention semantics")
    require((i, j) == (1, 2) and shape(node) == (1, rows, count*width),
            "invalid attention output")
    k, v = (unrepeat(n, rows, width, count) for n in (key, value))
    require(shape(k) == shape(v) and shape(key) == shape(value)
            and (key is k or shape(key) == shape(q))
            and (shape(key) == shape(q) or (grouped and count % shape(key)[1] == 0)), "invalid KV heads")
    q, cos, sin = rotate_inputs(q, width)
    k, kc, ks = rotate_inputs(k, width)
    require(cos is kc and sin is ks, "expected shared rotary inputs")
    return [heads(t, rows, width) for t in (q, k, v)], width, cos, sin, mask, sdpa


def lower(program):
    """Rebuild only the reachable DAG. Keep original parameter paths and aliases."""
    inputs = {s.arg.name: s for s in program.graph_signature.input_specs}
    tokens, = (n for n in program.graph.nodes if n.op == "placeholder"
               and inputs[n.name].kind.name == "USER_INPUT")
    rows, = shape(tokens)
    constants = static_values(program)
    graph = fx.Graph()
    ids = graph.placeholder("ids")
    attrs, refs, outputs = {}, {}, {}

    def weight(node):
        require(node.op == "placeholder" and inputs[node.name].kind.name == "PARAMETER",
                "expected checkpoint parameter")
        name = inputs[node.name].target
        tensor = program.state_dict[name]
        require(tensor.dtype == torch.bfloat16, "expected BF16 checkpoint")
        if name not in refs:
            attrs[name] = tensor
            refs[name] = graph.get_attr(name)
        return refs[name]

    def table(node, name, width):
        tensor = constants.get(node)
        require(tensor is not None and tensor.shape == (1, 1, rows, width)
                and tensor.dtype == torch.bfloat16, "expected static rotary tables")
        if name not in refs:
            attrs[name] = tensor[0, 0].contiguous()
            refs[name] = graph.get_attr(name)
        require(attrs[name].data_ptr() == tensor.data_ptr() or torch.equal(attrs[name], tensor[0, 0]),
                "multiple rotary tables")
        return refs[name]

    masks = set()

    def context(node):
        parts, width, cos, sin, mask, sdpa = attention(node, rows)
        if mask is not None and mask not in masks:
            bias = constants.get(mask)
            require(bias is not None and bias.shape == (1, 1, rows, rows)
                    and bias.dtype == (torch.bool if sdpa else torch.bfloat16),
                    "expected a fixed full causal mask")
            expected = (torch.tril(torch.ones_like(bias)) if sdpa else
                        torch.triu(torch.full_like(bias, torch.finfo(bias.dtype).min), 1))
            require(torch.equal(bias, expected), "expected a fixed full causal mask")
            masks.add(mask)
        values = []
        for idx, (source, norm) in enumerate(parts):
            x = visit(source)
            if norm:
                x = graph.call_function(group_rms, (x, weight(norm[0]), norm[1]))
            if idx < 2:
                span = shape(cos)[-1]
                params = (x, table(cos, "cos", span), table(sin, "sin", span))
                x = graph.call_function(rotary, params if span == width else (*params, width))
            values.append(x)
        if sdpa:
            grouped = shape(parts[0][0]) != shape(parts[1][0])
            return graph.call_function(causal_sdpa, (*values, width, grouped))
        return graph.call_function(causal_gqa, (*values, width))

    def visit(node):
        if node in outputs:
            return outputs[node]
        require(len(shape(node)) == 3 and shape(node)[:2] == (1, rows)
                and node.meta["val"].dtype == torch.bfloat16, f"expected BF16 token rows at {node}")
        op = node.target
        if op == aten.embedding.default:
            # Padding indices only affect gradients.
            w, batch, *padding = args(node, op, len(node.args))
            require(not padding or (len(padding) == 1 and type(padding[0]) is int), "unexpected embedding options")
            require(args(batch, aten.unsqueeze.default, 2) == (tokens, 0), "unexpected token source")
            result = graph.call_function(op, (weight(w), ids))
        elif op == aten.linear.default:
            x, w = args(node, op, 2)
            result = graph.call_function(op, (visit(x), weight(w)))
        elif op == aten.mul.Tensor and node.args[0].op == "placeholder":
            x, w, eps = normalize(node)
            result = graph.call_function(rms, (visit(x), weight(w), eps))
        elif op in (aten.add.Tensor, aten.mul.Tensor):
            x, y = args(node, op, 2)
            result = graph.call_function(op, (visit(x), visit(y)))
        elif op == aten.silu.default:
            x, = args(node, op, 1)
            result = graph.call_function(op, (visit(x),))
        elif op == aten.alias.default:
            x, = args(node, op, 1)
            result = visit(x)
        elif op == aten.reshape.default:
            result = context(node)
        else:
            raise ValueError(f"unsupported captured operation {op} at {node}")
        outputs[node] = result
        return result

    require(len(program.graph_signature.output_specs) == 1, "expected a stateless logits graph")
    output, = program.graph_signature.user_outputs
    end = next(n for n in program.graph.nodes if n.name == output)
    logits, axis, index = args(end, aten.select.int, 3)
    require((axis, index) == (0, 0), "expected one sequence of logits")
    # Bound traversal depth for long residual stacks.
    for node in program.graph.nodes:
        if (node.target == aten.add.Tensor and len(shape(node)) == 3
                and node.meta["val"].dtype == torch.bfloat16 and node not in constants):
            visit(node)
    graph.output(visit(logits))
    graph.lint()
    return fx.GraphModule(attrs, graph)
