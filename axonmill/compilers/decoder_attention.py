"""Stateless ATen expressions used both to export and to verify decoder calls."""
import operator

import torch

aten = torch.ops.aten


def _execute(op, *args, **kwargs):
    return op(*args, **kwargs)


def _rotate(call, x, cos, sin, rows, width, span):
    heads = call(aten.view.default, x, [rows, -1, width])
    if span < width:
        tail = call(aten.slice.Tensor, heads, 2, span, 2**63-1)
        heads = call(aten.slice.Tensor, heads, 2, 0, span)
    halves = call(aten.chunk.default, heads, 2, -1)
    a = call(operator.getitem, halves, 0)
    b = call(operator.getitem, halves, 1)
    direct = call(aten.mul.Tensor, heads, call(aten.unsqueeze.default, cos, 1))
    rotated = call(aten.cat.default, [call(aten.neg.default, b), a], -1)
    cross = call(aten.mul.Tensor, rotated, call(aten.unsqueeze.default, sin, 1))
    result = call(aten.add.Tensor, direct, cross)
    if span < width:
        result = call(aten.cat.default, [result, tail], -1)
    return call(aten.reshape_as.default, result, x)


def rotary(x, cos, sin, width=None):
    span = cos.size(1)
    if width is None:
        width = span
    if not 0 < span <= width or span % 2:
        raise ValueError("invalid rotary span")
    return _rotate(_execute, x, cos, sin, len(x), width, span)


def _attention(call, q, k, v, rows, width, repeat):
    def heads(x):
        return call(aten.transpose.int, call(aten.view.default, x, [rows, -1, width]), 0, 1)

    keys = call(aten.repeat_interleave.self_int, heads(k), repeat, 0)
    values = call(aten.repeat_interleave.self_int, heads(v), repeat, 0)
    dot = call(aten.matmul.default, heads(q), call(aten.transpose.int, keys, 1, 2))
    scores = call(aten.mul.Tensor, dot, width**-0.5)
    mask = call(aten.triu.default, call(aten.full_like.default, scores, -torch.inf), 1)
    masked = call(aten.add.Tensor, scores, mask)
    logits = call(aten._to_copy.default, masked, dtype=torch.float32)
    probs = call(aten.softmax.int, logits, -1)
    out = call(aten.matmul.default, call(aten._to_copy.default, probs, dtype=torch.bfloat16), values)
    return call(aten.reshape_as.default, call(aten.transpose.int, out, 0, 1), q)


def causal_gqa(q, k, v, width):
    return _attention(_execute, q, k, v, len(q), width, q.size(1)//k.size(1))


def fold_attention(graph, start):
    """Replay the expression against adjacent nodes before changing a graph copy."""
    nodes = []

    def check(op, *args, **kwargs):
        node = nodes[-1].next if nodes else start
        if node.op != "call_function" or node.target != op or node.args != args or node.kwargs != kwargs:
            raise ValueError(f"{start.name}: expected {op} at {node.name}")
        nodes.append(node)
        return node

    def operands(op):
        node = start
        while node.op == "call_function" and node.target != aten.reshape_as.default:
            if node.target == op and node.args and isinstance(node.args[0], torch.fx.Node):
                yield node.args[0]
            node = node.next

    def shape(x):
        val = x.meta["val"]
        if val.ndim != 2 or val.dtype != torch.bfloat16:
            raise ValueError("expected BF16 decoder matrix")
        return val.shape

    x = start.args[0]
    rows, columns = shape(x)
    width = start.args[1][-1]
    if type(width) is not int or width <= 0 or columns % width:
        raise ValueError("invalid head width")
    if start.next.target in (aten.chunk.default, aten.slice.Tensor):
        cos, sin = operands(aten.unsqueeze.default)
        span = shape(cos)[1]
        if not 0 < span <= width or span % 2 or shape(cos) != (rows, span) or shape(sin) != shape(cos):
            raise ValueError("invalid rotary tables")
        end = _rotate(check, x, cos, sin, rows, width, span)
        target, args = rotary, (x, cos, sin) if width == span else (x, cos, sin, width)
    else:
        _, v, q = operands(aten.view.default)
        if shape(v) != shape(x) or shape(q)[0] != rows or shape(q)[1] % columns:
            raise ValueError("invalid grouped attention dimensions")
        end = _attention(check, q, x, v, rows, width, shape(q)[1]//columns)
        target, args = causal_gqa, (q, x, v, width)
    if any(user not in nodes for n in nodes[:-1] for user in n.users):
        raise ValueError("shared decoder intermediate")
    end.target, end.args = target, args
    for n in reversed(nodes[:-1]):
        graph.erase_node(n)
    return end


def causal_sdpa(q, k, v, width, grouped):
    """Keep the exported SDPA arithmetic when replaying shorter prefixes."""
    def heads(x):
        return x.view(len(x), -1, width).transpose(0, 1)

    out = torch.nn.functional.scaled_dot_product_attention(
        heads(q), heads(k), heads(v), is_causal=True, enable_gqa=grouped)
    return out.transpose(0, 1).reshape_as(q)


def fold_sdpa(graph, node):
    """Match by edges so the three projections need not be adjacent."""
    grouped = node.kwargs.get("enable_gqa", False)
    if (node.args[3:] != (None, 0., True) or set(node.kwargs) - {"enable_gqa"}
            or type(grouped) is not bool):
        raise ValueError("expected causal SDPA with default scale and no dropout")

    def head(t):
        if (t.target != aten.transpose.int or t.args[1:] != (0, 1)
                or t.kwargs or any(u.target != aten.scaled_dot_product_attention.default for u in t.users)):
            raise ValueError("expected SDPA-only head transpose")
        view = t.args[0]
        if (view.target != aten.view.default or len(view.args) != 2 or view.kwargs
                or len(view.users) != 1):
            raise ValueError("expected private SDPA head view")
        x, dims = view.args
        val = x.meta["val"]
        if (val.ndim != 2 or val.dtype != torch.bfloat16 or len(dims) != 3
                or any(type(d) is not int for d in dims) or dims[0] != val.shape[0]
                or not 1 <= dims[2] <= 256 or val.shape[1] % dims[2]
                or dims[1] not in (-1, val.shape[1]//dims[2])):
            raise ValueError("invalid SDPA head layout")
        return x, dims[2], val.shape

    (q, width, qs), (k, kw, ks), (v, vw, vs) = map(head, node.args[:3])
    if (not width == kw == vw or ks != vs or qs[0] != ks[0] or not ks[1]
            or qs[1] % ks[1] or (not grouped and qs != ks)):
        raise ValueError("inconsistent SDPA heads")
    if len(node.users) != 1:
        raise ValueError("shared SDPA output")
    out, = node.users
    if (out.target != aten.transpose.int or out.args != (node, 0, 1)
            or out.kwargs or len(out.users) != 1):
        raise ValueError("expected private SDPA output transpose")
    end, = out.users
    if end.target != aten.reshape_as.default or end.args != (out, q) or end.kwargs:
        raise ValueError("expected SDPA query layout")
    end.target, end.args = causal_sdpa, (q, k, v, width, grouped)
    inputs = dict.fromkeys(node.args[:3])
    graph.erase_node(out)
    graph.erase_node(node)
    for transposed in inputs:
        if transposed.users:
            continue  # A later attention still reads the same head view.
        view = transposed.args[0]
        graph.erase_node(transposed)
        graph.erase_node(view)
