"""Stateless ATen expressions used both to export and to verify decoder calls."""
import operator

import torch

aten = torch.ops.aten


def _execute(op, *args, **kwargs):
    return op(*args, **kwargs)


def _rotate(call, x, cos, sin, rows, width):
    heads = call(aten.view.default, x, [rows, -1, width])
    halves = call(aten.chunk.default, heads, 2, -1)
    a = call(operator.getitem, halves, 0)
    b = call(operator.getitem, halves, 1)
    direct = call(aten.mul.Tensor, heads, call(aten.unsqueeze.default, cos, 1))
    rotated = call(aten.cat.default, [call(aten.neg.default, b), a], -1)
    cross = call(aten.mul.Tensor, rotated, call(aten.unsqueeze.default, sin, 1))
    return call(aten.reshape_as.default, call(aten.add.Tensor, direct, cross), x)


def rotary(x, cos, sin):
    return _rotate(_execute, x, cos, sin, len(x), cos.size(1))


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
    if start.next.target == aten.chunk.default:
        cos, sin = operands(aten.unsqueeze.default)
        if width % 2 or shape(cos) != (rows, width) or shape(sin) != shape(cos):
            raise ValueError("invalid rotary tables")
        end = _rotate(check, x, cos, sin, rows, width)
        target, args = rotary, (x, cos, sin)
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
